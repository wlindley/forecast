from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import datetime
import heapq
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.models import (
    ForecastContext,
    SeriesHistory,
    effective_normalize_by_active_entities,
)

SECONDS_PER_DAY = 86_400
SLOTS_PER_DAY = SECONDS_PER_DAY // INTERVAL_SECONDS
TOTAL_DIURNAL_BUCKETS = 2 * SLOTS_PER_DAY
_MIN_BUCKET_SAMPLES = 3
_DAYS_PER_YEAR = 365.25


@dataclass(frozen=True, slots=True)
class DenseSeriesGrid:

    start_utc: int
    timestamps_utc: NDArray[np.int64]
    values: NDArray[np.float64]
    active_entities: NDArray[np.int64]
    scale: float
    latest_ts: int | None
    latest_val: float | None
    use_norm: bool


@dataclass(frozen=True, slots=True)
class LocalTimeArrays:

    tod_slots: NDArray[np.intp]
    dow: NDArray[np.intp]
    is_weekend: NDArray[np.intp]
    doy_frac: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class DiurnalProfile:

    buckets: NDArray[np.float64]
    global_median: float


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def local_seconds_grid(timestamps_utc: NDArray[np.int64], tz: ZoneInfo) -> NDArray[np.int64]:
    if timestamps_utc.size == 0:
        return np.empty(0, dtype=np.int64)
    utc_days = timestamps_utc // SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    bound_offs = [_utc_offset_seconds(d * SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array(
                [_utc_offset_seconds(int(t), tz) for t in timestamps_utc[mask]],
                dtype=np.int64,
            )
    return timestamps_utc + offsets


def local_time_features(timestamps_utc: NDArray[np.int64], tz: ZoneInfo) -> LocalTimeArrays:
    local_sec = local_seconds_grid(timestamps_utc, tz)
    tod_slots = ((local_sec % SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    local_day = local_sec // SECONDS_PER_DAY
    dow = ((local_day + 3) % 7).astype(np.intp)
    is_weekend = (dow >= 5).astype(np.intp)
    doy_frac = ((local_day % _DAYS_PER_YEAR) / _DAYS_PER_YEAR).astype(np.float64)
    return LocalTimeArrays(tod_slots=tod_slots, dow=dow, is_weekend=is_weekend, doy_frac=doy_frac)


def local_bucket_for_ts(ts_utc: int, tz: ZoneInfo) -> tuple[int, int, int, float]:
    lt = local_time_features(np.array([ts_utc], dtype=np.int64), tz)
    tod = int(lt.tod_slots[0])
    wknd = int(lt.is_weekend[0])
    return wknd * SLOTS_PER_DAY + tod, tod, int(lt.dow[0]), float(lt.doy_frac[0])


def _window_start(history: SeriesHistory, as_of_utc: int, lookback_seconds: int) -> int:
    end_excl = as_of_utc + INTERVAL_SECONDS
    target_start = max(0, end_excl - lookback_seconds)
    if history.points:
        first_ts = history.points[0].timestamp_utc
        if first_ts > target_start:
            return first_ts
    return target_start


def _should_normalize_entities(
    history: SeriesHistory, context: ForecastContext, normalize_flag: bool
) -> bool:
    if not effective_normalize_by_active_entities(normalize_flag, context):
        return False
    max_entities = 0
    for pt in history.points:
        if pt.load_kw is not None and pt.active_entities > max_entities:
            max_entities = pt.active_entities
    return max_entities > 1


def _fill_grid_points(
    history: SeriesHistory,
    as_of_utc: int,
    win_start: int,
    use_norm: bool,
    values: NDArray[np.float64],
    entities: NDArray[np.int64],
) -> tuple[int | None, float | None, int]:
    latest_ts: int | None = None
    latest_val: float | None = None
    latest_ent = 1
    for pt in history.points:
        if pt.timestamp_utc < win_start or pt.timestamp_utc > as_of_utc or pt.load_kw is None:
            continue
        idx = (pt.timestamp_utc - win_start) // INTERVAL_SECONDS
        ent = pt.active_entities if pt.active_entities > 0 else 1
        val = pt.load_kw / float(ent) if use_norm else pt.load_kw
        values[idx] = val
        entities[idx] = ent
        latest_ts, latest_val, latest_ent = pt.timestamp_utc, val, ent
    return latest_ts, latest_val, latest_ent


def extract_series_grid(
    context: ForecastContext,
    lookback_seconds: int,
    normalize_by_active_entities: bool = True,
) -> DenseSeriesGrid:
    history = context.target
    use_norm = _should_normalize_entities(history, context, normalize_by_active_entities)
    win_start = _window_start(history, context.as_of_utc, lookback_seconds)
    n_steps = (context.as_of_utc - win_start) // INTERVAL_SECONDS + 1
    timestamps = win_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
    values = np.full(n_steps, np.nan, dtype=np.float64)
    entities = np.zeros(n_steps, dtype=np.int64)
    latest_ts, latest_val, latest_ent = _fill_grid_points(
        history, context.as_of_utc, win_start, use_norm, values, entities
    )
    scale = float(latest_ent) if use_norm else 1.0
    return DenseSeriesGrid(
        win_start, timestamps, values, entities, scale, latest_ts, latest_val, use_norm
    )


def _bucket_medians(
    buckets: NDArray[np.intp], values: NDArray[np.float64], n_buckets: int
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    valid = np.isfinite(values)
    if not bool(np.any(valid)):
        return np.full(n_buckets, np.nan, dtype=np.float64), np.zeros(n_buckets, dtype=np.intp)
    vb, vv = buckets[valid], values[valid]
    counts = np.bincount(vb, minlength=n_buckets)
    order = np.argsort(vb, kind="mergesort")
    sv = vv[order]
    starts = np.zeros(n_buckets + 1, dtype=np.intp)
    np.cumsum(counts, out=starts[1:])
    meds = np.full(n_buckets, np.nan, dtype=np.float64)
    for b in range(n_buckets):
        if counts[b] > 0:
            meds[b] = float(np.median(sv[starts[b] : starts[b + 1]]))
    return meds, counts


def build_diurnal_profile(
    tod_slots: NDArray[np.intp], is_weekend: NDArray[np.intp], values: NDArray[np.float64]
) -> DiurnalProfile:
    valid = values[np.isfinite(values)]
    global_med = float(np.median(valid)) if valid.size > 0 else 0.0
    buckets = is_weekend * SLOTS_PER_DAY + tod_slots
    b_meds, b_cnts = _bucket_medians(buckets, values, TOTAL_DIURNAL_BUCKETS)
    tod_meds, tod_cnts = _bucket_medians(tod_slots, values, SLOTS_PER_DAY)
    tod_fill = np.where(tod_cnts >= _MIN_BUCKET_SAMPLES, tod_meds, global_med)
    fallback = np.concatenate((tod_fill, tod_fill))
    profile = np.where(b_cnts >= _MIN_BUCKET_SAMPLES, b_meds, fallback)
    return DiurnalProfile(buckets=profile, global_median=global_med)


def _sorted_median(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


class _RunningMedian:

    __slots__ = ("_lo", "_hi")

    def __init__(self) -> None:
        self._lo: list[float] = []
        self._hi: list[float] = []

    def push(self, value: float) -> None:
        if not self._lo or value <= -self._lo[0]:
            heapq.heappush(self._lo, -value)
        else:
            heapq.heappush(self._hi, value)
        if len(self._lo) > len(self._hi) + 1:
            heapq.heappush(self._hi, -heapq.heappop(self._lo))
        elif len(self._hi) > len(self._lo):
            heapq.heappush(self._lo, -heapq.heappop(self._hi))

    def median(self) -> float:
        if not self._lo:
            return 0.0
        if len(self._lo) > len(self._hi):
            return -self._lo[0]
        return 0.5 * (-self._lo[0] + self._hi[0])


class CausalDiurnalTracker:

    __slots__ = ("_bucket_vals", "_tod_vals", "_global_med")

    def __init__(self) -> None:
        self._bucket_vals: list[list[float]] = [[] for _ in range(TOTAL_DIURNAL_BUCKETS)]
        self._tod_vals: list[list[float]] = [[] for _ in range(SLOTS_PER_DAY)]
        self._global_med = _RunningMedian()

    def add(self, tod_slot: int, is_weekend: int, value: float) -> None:
        if not math.isfinite(value):
            return
        bisect.insort(self._bucket_vals[is_weekend * SLOTS_PER_DAY + tod_slot], value)
        bisect.insort(self._tod_vals[tod_slot], value)
        self._global_med.push(value)

    def lookup(self, bucket: int) -> float:
        b_vals = self._bucket_vals[bucket]
        if len(b_vals) >= _MIN_BUCKET_SAMPLES:
            return _sorted_median(b_vals)
        t_vals = self._tod_vals[bucket % SLOTS_PER_DAY]
        if len(t_vals) >= _MIN_BUCKET_SAMPLES:
            return _sorted_median(t_vals)
        return self._global_med.median()


def lookup_diurnal_baseline(profile: DiurnalProfile, ts_utc: int, tz: ZoneInfo) -> float:
    bucket, _, _, _ = local_bucket_for_ts(ts_utc, tz)
    return float(profile.buckets[bucket])


def compute_series_robust_scale(values: NDArray[np.float64]) -> float:
    valid = values[np.isfinite(values)]
    if valid.size < 2:
        return 1.0
    med = float(np.median(valid))
    mad = 1.4826 * float(np.median(np.abs(valid - med)))
    if mad > 1e-6:
        return mad
    std = float(np.std(valid))
    return std if std > 1e-6 else 1.0
