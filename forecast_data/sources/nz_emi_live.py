"""NZ EMI live 5-minute Real-Time Dispatch (RTD) JSON API client and parser.

User docs:
    Construct `NzEmiLiveClient(http, api_key)` and call `fetch_window(start_utc, end_utc)`
    to pull live 5-minute RTD load and covariates with OData `$top`/`$skip`
    pagination and `Ocp-Apim-Subscription-Key` authentication. Pure helpers
    `resolve_nz_interval_utc` and `parse_rtd_json` run without HTTP I/O.

Maintainer docs:
    Depends only on `forecast_data.models`, `forecast_data.boundaries.http`, and
    `requests.HTTPError`. Live API timestamps (`FiveMinuteIntervalDatetime`) are
    naive NZ local times, so fall-back DST ambiguity is resolved by comparing
    both `fold=0` (+13:00) and `fold=1` (+12:00) candidates against UTC
    `RunDateTime`. Multi-unit POC rows are summed per `(timestamp_utc, poc)`
    across all paginated pages before emitting canonical `Quality.LIVE` records.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import requests

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import (
    NzCovariate, Observation, Quality, Source, align_5m_ceil, align_5m_floor,
    mw_to_kw, to_epoch_utc, validate_5m_timestamp,
)

NZ_TZ = ZoneInfo("Pacific/Auckland")
DEFAULT_LIVE_URL = "https://emi.azure-api.net/real-time-dispatch/"
DEFAULT_PAGE_SIZE = 1000
API_KEY_HEADER = "Ocp-Apim-Subscription-Key"
_DST_QUERY_PAD = timedelta(hours=1)


class NzEmiAuthError(RuntimeError):
    """Raised on missing API key or HTTP 401/403 from the NZ EMI live API."""


@dataclass(frozen=True)
class NzLiveBatch:
    """Canonical live NZ EMI observations and covariates."""
    observations: tuple[Observation, ...]
    covariates: tuple[NzCovariate, ...]


@dataclass
class _LiveAccum:
    load_kw: float | None = None
    gen_kw: float | None = None
    price: float | None = None


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    return datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text)


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got bool {value!r}")
    return float(value)


def resolve_nz_interval_utc(interval_str: str, run_datetime_str: str | None = None) -> int:
    """Convert NZ EMI `FiveMinuteIntervalDatetime` to aligned UTC epoch seconds."""
    dt = _parse_iso(interval_str)
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return validate_5m_timestamp(to_epoch_utc(dt))
    t0 = to_epoch_utc(dt.replace(tzinfo=NZ_TZ, fold=0))
    t1 = to_epoch_utc(dt.replace(tzinfo=NZ_TZ, fold=1))
    if t0 == t1 or not (run_datetime_str and run_datetime_str.strip()):
        return validate_5m_timestamp(t0)
    # Fall-back DST repeats 02:00..02:55 local time; pick the fold closest to UTC RunDateTime.
    run_dt = _parse_iso(run_datetime_str)
    if run_dt.tzinfo is None or run_dt.utcoffset() is None:
        run_dt = run_dt.replace(tzinfo=timezone.utc)
    run_utc = to_epoch_utc(run_dt)
    chosen = t0 if abs(run_utc - t0) <= abs(run_utc - t1) else t1
    return validate_5m_timestamp(chosen)


def _decode_rtd_rows(raw_json: str | bytes) -> list[Mapping[str, object]]:
    text = raw_json.decode("utf-8-sig") if isinstance(raw_json, bytes) else raw_json
    payload = json.loads(text)
    if isinstance(payload, dict) and isinstance(payload.get("value"), list):
        payload = payload["value"]
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list of RTD records, got {type(payload).__name__}")
    return payload


def _aggregate_rtd_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    start_utc: int | None = None,
    end_utc: int | None = None,
) -> NzLiveBatch:
    buckets: dict[tuple[int, str], _LiveAccum] = {}
    for row in rows:
        ts = resolve_nz_interval_utc(str(row["FiveMinuteIntervalDatetime"]), row.get("RunDateTime") and str(row["RunDateTime"]))
        if (start_utc is not None and ts < start_utc) or (end_utc is not None and ts >= end_utc):
            continue
        poc = str(row["PointOfConnectionCode"]).strip()
        acc = buckets.setdefault((ts, poc), _LiveAccum())
        load_mw = _optional_float(row.get("SPDLoadMegawatt"))
        if load_mw is not None:
            acc.load_kw = (acc.load_kw or 0.0) + mw_to_kw(load_mw)
        gen_mw = _optional_float(row.get("SPDGenerationMegawatt"))
        if gen_mw is not None:
            acc.gen_kw = (acc.gen_kw or 0.0) + mw_to_kw(gen_mw)
        if acc.price is None:
            acc.price = _optional_float(row.get("DollarsPerMegawattHour"))
    keys = sorted(buckets)
    obs = tuple(Observation(ts, Source.NZ_EMI, poc, buckets[(ts, poc)].load_kw, buckets[(ts, poc)].load_kw is None, Quality.LIVE) for ts, poc in keys)
    covs = tuple(NzCovariate(ts, poc, buckets[(ts, poc)].gen_kw, buckets[(ts, poc)].price, False, False, Quality.LIVE) for ts, poc in keys)
    return NzLiveBatch(obs, covs)


def parse_rtd_json(raw_json: str | bytes) -> NzLiveBatch:
    """Parse one NZ EMI live RTD JSON response into canonical `Quality.LIVE` rows."""
    return _aggregate_rtd_rows(_decode_rtd_rows(raw_json))


def _build_odata_filter(start_utc: int, end_utc: int, poc: str | None) -> str:
    # Pad local-time bounds by 1h so fall-back/spring-forward DST rows are never clipped by OData.
    lo_nz = (datetime.fromtimestamp(start_utc, tz=timezone.utc) - _DST_QUERY_PAD).astimezone(NZ_TZ)
    hi_nz = (datetime.fromtimestamp(end_utc, tz=timezone.utc) + _DST_QUERY_PAD).astimezone(NZ_TZ)
    clauses = [
        f"FiveMinuteIntervalDatetime ge datetime'{lo_nz:%Y-%m-%dT%H:%M:%S}'",
        f"FiveMinuteIntervalDatetime le datetime'{hi_nz:%Y-%m-%dT%H:%M:%S}'",
    ]
    if poc:
        safe_poc = poc.strip().replace("'", "''")
        clauses.append(f"PointOfConnectionCode eq '{safe_poc}'")
    return " and ".join(clauses)


class NzEmiLiveClient:
    """Authenticated OData client for the NZ EMI live 5-minute RTD endpoint."""

    def __init__(
        self,
        http: HttpClient,
        api_key: str,
        *,
        base_url: str = DEFAULT_LIVE_URL,
        page_size: int = DEFAULT_PAGE_SIZE,
        timeout_s: float = 30.0,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise NzEmiAuthError("NZ_EMI_API_KEY must be a non-empty string")
        if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
            raise ValueError(f"page_size must be a positive int, got {page_size!r}")
        self._http, self._api_key = http, api_key.strip()
        self._base_url, self._page_size, self._timeout_s = base_url, page_size, timeout_s

    def _get_page(self, odata_filter: str, skip: int) -> list[Mapping[str, object]]:
        query = urlencode({"$filter": odata_filter, "$top": self._page_size, "$skip": skip})
        url = f"{self._base_url}?{query}"
        try:
            raw = self._http.get(url, headers={API_KEY_HEADER: self._api_key}, timeout_s=self._timeout_s)
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if code in (401, 403):
                raise NzEmiAuthError(
                    f"NZ EMI live API authentication failed (HTTP {code}); "
                    "verify NZ_EMI_API_KEY and subscription approval."
                ) from None
            raise
        return _decode_rtd_rows(raw)

    def fetch_window(self, start_utc: int, end_utc: int, *, poc: str | None = None) -> NzLiveBatch:
        """Fetch and aggregate live RTD rows in half-open UTC window `[start, end)`."""
        start = align_5m_floor(start_utc)
        end = align_5m_ceil(end_utc)
        if start > end:
            raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
        if start == end:
            return NzLiveBatch((), ())
        odata_filter = _build_odata_filter(start, end, poc)
        all_rows: list[Mapping[str, object]] = []
        skip = 0
        while True:
            page = self._get_page(odata_filter, skip)
            all_rows.extend(page)
            if len(page) < self._page_size:
                break
            skip += self._page_size
        return _aggregate_rtd_rows(all_rows, start_utc=start, end_utc=end)
