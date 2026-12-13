from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster
from forecasting.baselines.diurnal_ratio import _build_causal_profiles, _row_median_and_count
from forecasting.baselines.ramp_blended_seasonal import _local_slots_grid, _theil_sen_slopes
from forecasting.models import (
    CovariatePoint,
    ForecastContext,
    ForecastRequest,
    SeriesHistory,
)

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MAD_MEAN_TO_SIGMA = 1.2533141373155001
_GET_TS = attrgetter("timestamp_utc")
_GET_ENT = attrgetter("active_entities")
_PERSISTENCE_MAX_STALENESS = 3600
_DIURNAL_MIN_RATIO = 0.25
_DIURNAL_MAX_RATIO = 4.0
_DIURNAL_RATIO_STEPS = 3600 // INTERVAL_SECONDS
_DIURNAL_DAMP_HL = 10_800.0
_DIURNAL_CAL_WINDOW = 28 * _SECONDS_PER_DAY
_DIURNAL_CAL_STRIDE = 3600
_DIURNAL_WEIGHT_HL = 14.0 * _SECONDS_PER_DAY
_DIURNAL_MIN_CAL = 24
_RAMP_SLOPE_STEPS = 1800 // INTERVAL_SECONDS
_RAMP_PHI = 0.85
_RAMP_TAU_RAMP = 2400.0
_RAMP_TAU_LEVEL = 10_800.0
_RAMP_STRIDE = 3600
_RAMP_LOOKBACK = 35 * _SECONDS_PER_DAY
_RAMP_WEIGHT_HL = 14.0 * _SECONDS_PER_DAY
_PRQ_LOOKBACK = 35 * _SECONDS_PER_DAY
_PRQ_HALF_SLOTS = 1800 // INTERVAL_SECONDS
_PRQ_MIN_SAMPLES = 5
_SQ_LOOKBACK = 42 * _SECONDS_PER_DAY
_SQ_SLOT_WINDOW = 1
_SQ_HALF_LIFE_SEC = 14.0 * _SECONDS_PER_DAY
_SQ_MIN_SAMPLES = 10


def _build_theil_sen_cache() -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    pair_i, pair_j = np.triu_indices(_RAMP_SLOPE_STEPS + 1, k=1)
    pi, pj = pair_i.astype(np.intp), pair_j.astype(np.intp)
    inv_dt = 1.0 / (pj - pi).astype(np.float64)
    diff_mat = np.zeros((_RAMP_SLOPE_STEPS + 1, pi.size), dtype=np.float64)
    cols = np.arange(pi.size, dtype=np.intp)
    diff_mat[pj, cols] = inv_dt
    diff_mat[pi, cols] = -inv_dt
    return diff_mat, pi, pj, inv_dt


_TS_DIFF_MAT, _TS_PAIR_I, _TS_PAIR_J, _TS_INV_DT = _build_theil_sen_cache()


@dataclass(frozen=True, slots=True)
class SharedHistory:
    ts_start: int
    as_of_utc: int
    tz: ZoneInfo
    per_active_mean: bool
    const_offset: int | None
    dense_load: NDArray[np.float64]
    dense_entities: NDArray[np.float64]
    dense_z: NDArray[np.float64]
    local_day: NDArray[np.int64]
    day_type: NDArray[np.int8]
    tod_slot: NDArray[np.int16]
    last_valid: NDArray[np.int32]
    day_origin: int
    n_days: int
    day_grid_z: NDArray[np.float64]
    day_grid_ts: NDArray[np.int64]
    day_is_weekend: NDArray[np.bool_]
    grid_has_nan: bool


@dataclass(frozen=True, slots=True)
class CausalProfiles:
    prof_stack: NDArray[np.float64]
    has_prof: NDArray[np.bool_]
    day_ckpt: NDArray[np.int32]
    sigma_dev: NDArray[np.float64]
    sigma_diff: NDArray[np.float64]
    eps_by_day: NDArray[np.float64]


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts_utc: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts_utc + _utc_offset_seconds(ts_utc, tz)
    tod_slot = (local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS
    day_type = 1 if ((local_sec // _SECONDS_PER_DAY) + 3) % 7 >= 5 else 0
    return day_type, tod_slot


def _extract_dense_arrays(history: SeriesHistory) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    pts = history.points
    ts_start = pts[0].timestamp_utc
    n_steps = (history.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    if len(pts) == n_steps and pts[-1].timestamp_utc == history.as_of_utc:
        loads = np.array([math.nan if p.load_kw is None else p.load_kw for p in pts], dtype=np.float64)
        ents = np.fromiter(map(_GET_ENT, pts), dtype=np.float64, count=n_steps)
        return ts_start, loads, ents
    loads = np.full(n_steps, np.nan, dtype=np.float64)
    ents = np.zeros(n_steps, dtype=np.float64)
    for pt in pts:
        if pt.load_kw is not None:
            idx = (pt.timestamp_utc - ts_start) // INTERVAL_SECONDS
            loads[idx] = pt.load_kw
            ents[idx] = float(pt.active_entities)
    return ts_start, loads, ents


def _check_constant_offset(ts_start: int, n_steps: int, tz: ZoneInfo) -> int | None:
    if tz.key == "UTC":
        return 0
    first_off = _utc_offset_seconds(ts_start, tz)
    end_ts = ts_start + (n_steps - 1) * INTERVAL_SECONDS
    probe = ts_start + 7 * _SECONDS_PER_DAY
    while probe < end_ts:
        if _utc_offset_seconds(probe, tz) != first_off:
            return None
        probe += 7 * _SECONDS_PER_DAY
    return first_off if _utc_offset_seconds(end_ts, tz) == first_off else None


def _project_grid_time(
    ts_start: int, n_steps: int, tz: ZoneInfo
) -> tuple[int | None, NDArray[np.int64], NDArray[np.int8], NDArray[np.int16]]:
    const_off = _check_constant_offset(ts_start, n_steps, tz)
    if const_off is not None:
        local_sec = ts_start + const_off + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
        local_day = local_sec // _SECONDS_PER_DAY
        tod_i16 = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.int16)
        day_type = (((local_day + 3) % 7) >= 5).astype(np.int8)
        return const_off, local_day, day_type, tod_i16
    buckets, tod = _local_slots_grid(ts_start, n_steps, tz)
    tod_i16 = tod.astype(np.int16)
    day_type = (buckets >= _SLOTS_PER_DAY).astype(np.int8)
    local_day = np.empty(n_steps, dtype=np.int64)
    cur_day = (ts_start + _utc_offset_seconds(ts_start, tz)) // _SECONDS_PER_DAY
    wraps = np.flatnonzero(tod_i16[1:] < tod_i16[:-1]) + 1
    prev = 0
    for w in wraps.tolist():
        local_day[prev:w] = cur_day
        cur_day += 1
        prev = w
    local_day[prev:] = cur_day
    return None, local_day, day_type, tod_i16


