"""Zero-fit seasonal time-of-day quantile baseline forecaster and versioned JSON codec.

User docs:
    Construct `SeasonalQuantileForecaster(lookback_seconds=3_628_800, slot_window=1,
    half_life_days=14.0, min_samples=10, normalize_by_active_entities=True)` to
    predict the requested target quantile directly from historical loads matching
    the target's local `(day_type, time_of_day)` slot without fitting. Persist
    with `SeasonalQuantileCodec` via `ForecasterStore` or resolve via
    `default_registry().create("seasonal_quantile", ...)`.

Maintainer docs:
    Depends only on stdlib, `forecast_common.validation`, `forecast_data`,
    `forecasting.models`, and `forecasting.base` (zero third-party dependencies).
    Requests `lookback_seconds + INTERVAL_SECONDS` in `ForecasterSpec.history`
    so points at exact age `== lookback_seconds` are always fetched. Uses local
    calendar-day iteration with O(1) dense-grid lookup (binary-search fallback)
    to keep 42-day `Pacific/Auckland` inference well below 0.5 ms/call while
    preserving exact DST gap and fold semantics.
"""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

from forecast_common.validation import require_finite_float, require_non_neg_int
from forecast_data import INTERVAL_SECONDS
from forecasting.models import HistoryPoint

SEASONAL_QUANTILE_MODEL_NAME = "seasonal_quantile"
SEASONAL_QUANTILE_MODEL_VERSION = "1"
SEASONAL_QUANTILE_FORMAT_VERSION = "1"

DEFAULT_LOOKBACK_SECONDS = 42 * 86_400
DEFAULT_SLOT_WINDOW = 1
DEFAULT_HALF_LIFE_DAYS = 14.0
DEFAULT_MIN_SAMPLES = 10
DEFAULT_NORMALIZE_BY_ACTIVE_ENTITIES = True

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MAX_SLOT_WINDOW = _SLOTS_PER_DAY // 2


def _validate_slot_window(value: object) -> int:
    window = require_non_neg_int(value, "slot_window")
    if window > _MAX_SLOT_WINDOW:
        raise ValueError(f"slot_window must be <= {_MAX_SLOT_WINDOW}, got {window!r}")
    return window


def _validate_half_life_days(value: object) -> float | None:
    if value is None:
        return None
    half_life = require_finite_float(value, "half_life_days")
    if half_life <= 0.0:
        raise ValueError(f"half_life_days must be > 0 or None, got {value!r}")
    return half_life


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _lookup_point(points: tuple[HistoryPoint, ...], ts: int, first_ts: int) -> HistoryPoint | None:
    """Locate `HistoryPoint` at `ts` using an O(1) dense-grid hint with binary-search fallback."""
    n = len(points)
    idx = (ts - first_ts) // INTERVAL_SECONDS
    if 0 <= idx < n and points[idx].timestamp_utc == ts:
        return points[idx]
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if points[mid].timestamp_utc < ts:
            lo = mid + 1
        else:
            hi = mid
    if lo < n and points[lo].timestamp_utc == ts:
        return points[lo]
    return None


def _dst_day_candidates(local_day: date, slots: tuple[int, ...], tz: ZoneInfo) -> list[int]:
    """Resolve valid UTC timestamps for `slots` on a DST transition day (handling gaps and folds)."""
    timestamps: list[int] = []
    for slot in slots:
        hour, minute = divmod(slot * 5, 60)
        seen_ts: int | None = None
        for fold in (0, 1):
            dt = datetime(local_day.year, local_day.month, local_day.day, hour, minute, tzinfo=tz, fold=fold)
            ts = int(dt.timestamp())
            if ts == seen_ts:
                continue
            rt = datetime.fromtimestamp(ts, tz=tz)
            if rt.date() == local_day and rt.hour == hour and rt.minute == minute:
                timestamps.append(ts)
                seen_ts = ts
    return timestamps


@lru_cache(maxsize=2048)
def _standard_day_base_utc(tz_name: str, day_ord: int) -> int | None:
    """Return UTC timestamp of local 00:00 if `day_ord` is a standard 24h day, else `None` (DST day)."""
    tz = ZoneInfo(tz_name)
    local_day = date.fromordinal(day_ord)
    dt_start = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz, fold=0)
    dt_end = datetime(local_day.year, local_day.month, local_day.day, 23, 55, tzinfo=tz, fold=1)
    if dt_start.utcoffset() == dt_end.utcoffset():
        base_ts = int(dt_start.timestamp())
        rt = datetime.fromtimestamp(base_ts, tz=tz)
        if rt.date() == local_day and rt.hour == 0 and rt.minute == 0:
            return base_ts
    return None


def _day_timestamps(tz_name: str, tz: ZoneInfo, day_ord: int, slots: tuple[int, ...]) -> tuple[int, ...]:
    base_ts = _standard_day_base_utc(tz_name, day_ord)
    if base_ts is not None:
        return tuple(base_ts + slot * INTERVAL_SECONDS for slot in slots)
    return tuple(_dst_day_candidates(date.fromordinal(day_ord), slots, tz))


def _collect_matching_points(
    points: tuple[HistoryPoint, ...],
    min_ts: int,
    max_ts: int,
    slots: tuple[int, ...],
    tz_name: str,
    tz: ZoneInfo,
    target_is_weekend: bool,
) -> tuple[list[HistoryPoint], list[HistoryPoint]]:
    """Collect valid points within `[min_ts, max_ts]` matching `slots` into `(same_day_type, all_days)`."""
    eff_min, eff_max = max(min_ts, points[0].timestamp_utc), min(max_ts, points[-1].timestamp_utc)
    if eff_min > eff_max:
        return [], []
    first_ts = points[0].timestamp_utc
    start_ord = datetime.fromtimestamp(eff_min, tz=tz).date().toordinal()
    end_ord = datetime.fromtimestamp(eff_max, tz=tz).date().toordinal()
    stratified: list[HistoryPoint] = []
    all_days: list[HistoryPoint] = []
    for day_ord in range(start_ord, end_ord + 1):
        # Ordinal 1 is Monday 0001-01-01, so (day_ord - 1) % 7 matches date.weekday() without allocating dates.
        same_type = ((day_ord - 1) % 7 >= 5) == target_is_weekend
        for ts in _day_timestamps(tz_name, tz, day_ord, slots):
            if eff_min <= ts <= eff_max:
                pt = _lookup_point(points, ts, first_ts)
                if pt is not None and pt.load_kw is not None:
                    all_days.append(pt)
                    if same_type:
                        stratified.append(pt)
    return stratified, all_days
