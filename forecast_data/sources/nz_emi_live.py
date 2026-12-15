from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote, urlencode

import requests

from forecast_common.validation import require_pos_int
from forecast_data.boundaries.http import HttpClient
from forecast_data.models import (
    INTERVAL_SECONDS, Quality, align_5m_ceil, align_5m_floor, to_epoch_utc, validate_5m_timestamp,
)
from forecast_data.sources.base import SourceAuthError
from forecast_data.sources.nz_emi_common import (
    NZ_TZ, NzDispatchBatch, NzRtdAccumulator, decode_utf8_text, parse_optional_float,
    parse_rtd_run_key,
)

DEFAULT_LIVE_URL = "https://emi.azure-api.net/real-time-dispatch/"
API_KEY_HEADER = "Ocp-Apim-Subscription-Key"


class NzEmiAuthError(SourceAuthError):
    pass


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    return datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text)


def resolve_nz_interval_utc(interval_str: str, run_datetime_str: str | None = None) -> int:
    dt = _parse_iso(interval_str)
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return validate_5m_timestamp(to_epoch_utc(dt))
    t0 = to_epoch_utc(dt.replace(tzinfo=NZ_TZ, fold=0))
    t1 = to_epoch_utc(dt.replace(tzinfo=NZ_TZ, fold=1))
    if t0 == t1 or not (run_datetime_str and run_datetime_str.strip()):
        return validate_5m_timestamp(t0)
    run_dt = _parse_iso(run_datetime_str)
    if run_dt.tzinfo is None or run_dt.utcoffset() is None:
        run_dt = run_dt.replace(tzinfo=timezone.utc)
    run_utc = to_epoch_utc(run_dt)
    chosen = t0 if abs(run_utc - t0) <= abs(run_utc - t1) else t1
    return validate_5m_timestamp(chosen)


def _decode_rtd_rows(raw_json: str | bytes) -> list[Mapping[str, object]]:
    payload = json.loads(decode_utf8_text(raw_json))
    if isinstance(payload, dict) and isinstance(payload.get("value"), list):
        payload = payload["value"]
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list of RTD records, got {type(payload).__name__}")
    return payload


def _add_rtd_rows(
    acc: NzRtdAccumulator,
    rows: Iterable[Mapping[str, object]],
    *,
    start_utc: int | None = None,
    end_utc: int | None = None,
) -> None:
    for row in rows:
        run_raw = row.get("RunDateTime")
        run_str = None if run_raw is None else str(run_raw)
        ts = resolve_nz_interval_utc(str(row["FiveMinuteIntervalDatetime"]), run_str)
        if (start_utc is not None and ts < start_utc) or (end_utc is not None and ts >= end_utc):
            continue
        case_raw = row.get("CaseID")
        case_str = None if case_raw is None else str(case_raw)
        acc.add(
            ts,
            str(row["PointOfConnectionCode"]),
            load_mw=parse_optional_float(row.get("SPDLoadMegawatt")),
            gen_mw=parse_optional_float(row.get("SPDGenerationMegawatt")),
            price=parse_optional_float(row.get("DollarsPerMegawattHour")),
            run_key=parse_rtd_run_key(run_str, case_str),
        )


def parse_rtd_json(raw_json: str | bytes) -> NzDispatchBatch:
    acc = NzRtdAccumulator()
    _add_rtd_rows(acc, _decode_rtd_rows(raw_json))
    return acc.build(Quality.LIVE)


def _plan_nz_interval_labels(start_utc: int, end_utc: int) -> tuple[str, ...]:
    labels: list[str] = []
    seen: set[str] = set()
    for ts in range(start_utc, end_utc, INTERVAL_SECONDS):
        label = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(NZ_TZ).strftime("%Y-%m-%dT%H:%M")
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return tuple(labels)


def _build_odata_filter(interval_label: str, poc: str | None) -> str:
    clauses = [f"FiveMinuteIntervalDatetime eq datetime'{interval_label}'"]
    if poc:
        safe_poc = poc.strip().replace("'", "''")
        clauses.append(f"PointOfConnectionCode eq '{safe_poc}'")
    return " and ".join(clauses)


class NzEmiLiveClient:

    def __init__(
        self,
        http: HttpClient,
        api_key: str,
        *,
        base_url: str = DEFAULT_LIVE_URL,
        timeout_s: float = 30.0,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise NzEmiAuthError("NZ_EMI_API_KEY must be a non-empty string")
        self._http, self._api_key = http, api_key.strip()
        self._base_url = base_url
        self._timeout_s = timeout_s

    def _get_rows(self, odata_filter: str) -> list[Mapping[str, object]]:
        query = urlencode({"$filter": odata_filter}, quote_via=quote)
        url = f"{self._base_url}?{query}"
        headers = {API_KEY_HEADER: self._api_key, "Accept": "application/json"}
        try:
            raw = self._http.get(url, headers=headers, timeout_s=self._timeout_s)
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code in (401, 403):
                raise NzEmiAuthError(
                    f"NZ EMI live API authentication failed (HTTP {code}); "
                    "verify NZ_EMI_API_KEY and subscription approval."
                ) from None
            raise
        return _decode_rtd_rows(raw)

    def fetch_window(
        self,
        start_utc: int,
        end_utc: int,
        *,
        poc: str | None = None,
        workers: int = 1,
    ) -> NzDispatchBatch:
        eff_workers = require_pos_int(workers, "workers")
        start = align_5m_floor(start_utc)
        end = align_5m_ceil(end_utc)
        if start > end:
            raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
        if start == end:
            return NzDispatchBatch((), ())
        filters = tuple(_build_odata_filter(label, poc) for label in _plan_nz_interval_labels(start, end))
        if eff_workers == 1 or len(filters) <= 1:
            batches = [self._get_rows(flt) for flt in filters]
        else:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(filters))) as pool:
                batches = list(pool.map(self._get_rows, filters))
        acc = NzRtdAccumulator()
        for rows in batches:
            _add_rtd_rows(acc, rows, start_utc=start, end_utc=end)
        return acc.build(Quality.LIVE)
