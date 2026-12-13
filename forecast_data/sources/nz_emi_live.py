from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, urlencode

import requests

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import (
    INTERVAL_SECONDS, Quality, align_5m_ceil, align_5m_floor, to_epoch_utc, validate_5m_timestamp,
)
from forecast_data.sources.base import SourceAuthError
from forecast_data.sources.nz_emi_common import (
    NZ_TZ, NzDispatchBatch, NzRtdAccumulator, decode_utf8_text,
    nz_trading_day_grid_utc, parse_optional_float,
)

DEFAULT_LIVE_URL = "https://emi.azure-api.net/real-time-dispatch/"
DEFAULT_MAX_INTERVALS_PER_REQUEST = 24
API_KEY_HEADER = "Ocp-Apim-Subscription-Key"
_NORMAL_DAY_SLOTS = 288
_DST_INTERVAL_PAD = 12
_MAX_DAY_SLOTS = 300


class NzEmiAuthError(SourceAuthError):
    pass


@dataclass(frozen=True, slots=True)
class _RtdWindowSlice:
    trading_date: date
    slice_start_utc: int
    slice_end_utc: int
    query_lo_interval: int
    query_hi_interval: int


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
        ts = resolve_nz_interval_utc(
            str(row["FiveMinuteIntervalDatetime"]),
            None if run_raw is None else str(run_raw),
        )
        if (start_utc is not None and ts < start_utc) or (end_utc is not None and ts >= end_utc):
            continue
        acc.add(
            ts,
            str(row["PointOfConnectionCode"]),
            load_mw=parse_optional_float(row.get("SPDLoadMegawatt")),
            gen_mw=parse_optional_float(row.get("SPDGenerationMegawatt")),
            price=parse_optional_float(row.get("DollarsPerMegawattHour")),
        )


def parse_rtd_json(raw_json: str | bytes) -> NzDispatchBatch:
    acc = NzRtdAccumulator()
    _add_rtd_rows(acc, _decode_rtd_rows(raw_json))
    return acc.build(Quality.LIVE)


def _plan_day_slices(day: date, start_utc: int, end_utc: int, max_intervals: int) -> list[_RtdWindowSlice]:
    grid = nz_trading_day_grid_utc(day)
    day_start, last_slot = grid[0], end_utc - INTERVAL_SECONDS
    lo_ts, hi_ts = max(start_utc, day_start), min(last_slot, grid[-1])
    if lo_ts > hi_ts:
        return []
    lo_idx = (lo_ts - day_start) // INTERVAL_SECONDS
    hi_idx = (hi_ts - day_start) // INTERVAL_SECONDS
    pad = 0 if len(grid) == _NORMAL_DAY_SLOTS else _DST_INTERVAL_PAD
    slices: list[_RtdWindowSlice] = []
    for chunk_lo in range(lo_idx, hi_idx + 1, max_intervals):
        chunk_hi = min(hi_idx, chunk_lo + max_intervals - 1)
        slices.append(_RtdWindowSlice(
            trading_date=day,
            slice_start_utc=day_start + chunk_lo * INTERVAL_SECONDS,
            slice_end_utc=day_start + (chunk_hi + 1) * INTERVAL_SECONDS,
            query_lo_interval=max(1, chunk_lo + 1 - pad),
            query_hi_interval=min(_MAX_DAY_SLOTS, chunk_hi + 1 + pad),
        ))
    return slices


def _plan_window_slices(start_utc: int, end_utc: int, max_intervals: int) -> tuple[_RtdWindowSlice, ...]:
    first_day = datetime.fromtimestamp(start_utc, tz=timezone.utc).astimezone(NZ_TZ).date()
    last_day = datetime.fromtimestamp(end_utc - INTERVAL_SECONDS, tz=timezone.utc).astimezone(NZ_TZ).date()
    slices: list[_RtdWindowSlice] = []
    day = first_day
    while day <= last_day:
        slices.extend(_plan_day_slices(day, start_utc, end_utc, max_intervals))
        day += timedelta(days=1)
    return tuple(slices)


def _build_odata_filter(window_slice: _RtdWindowSlice, poc: str | None) -> str:
    clauses = [f"FiveMinuteIntervalDatetime eq datetime'{window_slice.trading_date:%Y-%m-%d}T00:00'"]
    lo_num, hi_num = window_slice.query_lo_interval, window_slice.query_hi_interval
    if lo_num == hi_num:
        clauses.append(f"FiveMinuteIntervalNumber eq {lo_num}")
    else:
        clauses.append(f"FiveMinuteIntervalNumber ge {lo_num}")
        clauses.append(f"FiveMinuteIntervalNumber le {hi_num}")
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
        max_intervals_per_request: int = DEFAULT_MAX_INTERVALS_PER_REQUEST,
        timeout_s: float = 30.0,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise NzEmiAuthError("NZ_EMI_API_KEY must be a non-empty string")
        if (
            isinstance(max_intervals_per_request, bool)
            or not isinstance(max_intervals_per_request, int)
            or max_intervals_per_request <= 0
        ):
            raise ValueError(f"max_intervals_per_request must be a positive int, got {max_intervals_per_request!r}")
        self._http, self._api_key = http, api_key.strip()
        self._base_url = base_url
        self._max_intervals = max_intervals_per_request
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

    def fetch_window(self, start_utc: int, end_utc: int, *, poc: str | None = None) -> NzDispatchBatch:
        start = align_5m_floor(start_utc)
        end = align_5m_ceil(end_utc)
        if start > end:
            raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
        if start == end:
            return NzDispatchBatch((), ())
        acc = NzRtdAccumulator()
        for window_slice in _plan_window_slices(start, end, self._max_intervals):
            rows = self._get_rows(_build_odata_filter(window_slice, poc))
            _add_rtd_rows(acc, rows, start_utc=window_slice.slice_start_utc, end_utc=window_slice.slice_end_utc)
        return acc.build(Quality.LIVE)
