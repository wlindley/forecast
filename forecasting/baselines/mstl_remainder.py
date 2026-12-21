from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.baselines._tail_math import (
    weighted_effective_sample_size,
    weighted_linear_quantile,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    effective_normalize_by_active_entities,
    require_aligned_span,
)

MSTL_REMAINDER_MODEL_NAME = "mstl_remainder"
MSTL_REMAINDER_MODEL_VERSION = "1"
MSTL_REMAINDER_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_MAX_POLISH_ITERATIONS = 10
_MAD_TO_SIGMA = 1.4826
_SIGMA_FLOOR = 1e-6
_SIGMA_FLOOR_RATIO = 0.25


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


@dataclass(frozen=True)
class MstlRemainderConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    normalize_by_active_entities: bool = True
    trend_window_seconds: int = _SECONDS_PER_DAY
    polish_iterations: int = 3
    weekly_coarse_seconds: int = 3600
    phi: float = 0.92
    calibration_stride_seconds: int = 1800
    weight_half_life_seconds: int = 14 * _SECONDS_PER_DAY
    min_calibration_samples: int = 24

    def __post_init__(self) -> None:
        self._validate_window_params()
        self._validate_model_params()

    def _validate_window_params(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        trend = require_aligned_span(self.trend_window_seconds, "trend_window_seconds", allow_zero=False)
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        if trend < 2 * INTERVAL_SECONDS or trend > lb:
            raise ValueError(
                f"trend_window_seconds ({trend}) must be in [{2 * INTERVAL_SECONDS}, {lb}]"
            )
        coarse = require_aligned_span(self.weekly_coarse_seconds, "weekly_coarse_seconds", allow_zero=False)
        if _SECONDS_PER_DAY % coarse != 0:
            raise ValueError(f"weekly_coarse_seconds ({coarse}) must divide {_SECONDS_PER_DAY}")
        require_aligned_span(self.calibration_stride_seconds, "calibration_stride_seconds", allow_zero=False)

    def _validate_model_params(self) -> None:
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        iters = require_pos_int(self.polish_iterations, "polish_iterations")
        if iters > _MAX_POLISH_ITERATIONS:
            raise ValueError(f"polish_iterations ({iters}) must be <= {_MAX_POLISH_ITERATIONS}")
        phi_val = require_finite_float(self.phi, "phi")
        if not (0.0 <= phi_val < 1.0):
            raise ValueError(f"phi must be in [0.0, 1.0), got {phi_val!r}")
        object.__setattr__(self, "phi", phi_val)
        require_pos_int(self.weight_half_life_seconds, "weight_half_life_seconds")
        require_pos_int(self.min_calibration_samples, "min_calibration_samples")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MstlRemainderConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid MstlRemainderConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(MstlRemainderConfig))


@dataclass(frozen=True, slots=True)
class _BucketIndex:
    n_buckets: int
    max_c: int
    uniform: bool
    counts: NDArray[np.intp]
    order: NDArray[np.intp]
    dest: NDArray[np.intp]
    valid_rows: NDArray[np.intp]
    lo: NDArray[np.intp]
    hi: NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class _LocalGrid:
    tod_slot: NDArray[np.intp]
    weekly_bucket: NDArray[np.intp]
    dow_eligible: NDArray[np.bool_]
    n_obs_days: int
    n_coarse: int


@dataclass(frozen=True, slots=True)
class _DiurnalStats:
    counts: NDArray[np.intp]
    lo_val: NDArray[np.float64]
    hi_val: NDArray[np.float64]
    prev_val: NDArray[np.float64]
    next_val: NDArray[np.float64]
    center: float


@dataclass(frozen=True, slots=True)
class _DecomposedSeries:
    y: NDArray[np.float64]
    trend: NDArray[np.float64]
    diurnal: NDArray[np.float64]
    diurnal_stats: _DiurnalStats | None
    weekly: NDArray[np.float64]
    remainder: NDArray[np.float64]
    tod_index: _BucketIndex
    valid: NDArray[np.bool_]


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _dst_offsets(start_utc: int, n_steps: int, tz: ZoneInfo) -> NDArray[np.int64]:
    offsets = np.empty(n_steps, dtype=np.int64)
    anchor_step = _DST_ANCHOR_SECONDS // INTERVAL_SECONDS
    pos, prev_off = 0, _utc_offset_seconds(start_utc, tz)
    while pos < n_steps:
        nxt = min(pos + anchor_step, n_steps - 1)
        nxt_off = prev_off if nxt == pos else _utc_offset_seconds(start_utc + nxt * INTERVAL_SECONDS, tz)
        if nxt_off == prev_off:
            offsets[pos : nxt + 1] = prev_off
        else:
            lo, hi = pos, nxt
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _utc_offset_seconds(start_utc + mid * INTERVAL_SECONDS, tz) == prev_off:
                    lo = mid
                else:
                    hi = mid
            offsets[pos:hi] = prev_off
            offsets[hi : nxt + 1] = nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    return offsets


def _build_local_grid(
    start_utc: int, n_steps: int, valid: NDArray[np.bool_], coarse_steps: int, tz: ZoneInfo
) -> _LocalGrid:
    offsets = _dst_offsets(start_utc, n_steps, tz)
    local_sec = start_utc + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    dow = ((local_day + 3) % 7).astype(np.intp)
    tod_slot = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    n_coarse = _SLOTS_PER_DAY // coarse_steps
    weekly_bucket = dow * n_coarse + (tod_slot // coarse_steps)
    d0 = int(local_day[0])
    present = np.bincount((local_day[valid] - d0).astype(np.intp)) > 0
    obs_days = np.flatnonzero(present) + d0
    dow_day_counts = np.bincount(((obs_days + 3) % 7).astype(np.intp), minlength=7)
    return _LocalGrid(tod_slot, weekly_bucket, dow_day_counts >= 2, int(obs_days.size), n_coarse)


def _project_target_slot(target_utc: int, coarse_steps: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = target_utc + _utc_offset_seconds(target_utc, tz)
    local_day = local_sec // _SECONDS_PER_DAY
    dow = (local_day + 3) % 7
    tod_slot = (local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS
    n_coarse = _SLOTS_PER_DAY // coarse_steps
    return tod_slot, dow * n_coarse + (tod_slot // coarse_steps)


def _extract_window_values(
    points: tuple[HistoryPoint, ...], window_start: int, as_of_utc: int, normalize: bool
) -> NDArray[np.float64]:
    n_steps = (as_of_utc - window_start) // INTERVAL_SECONDS + 1
    if points and (points[-1].timestamp_utc - points[0].timestamp_utc) == (len(points) - 1) * INTERVAL_SECONDS:
        lo = (window_start - points[0].timestamp_utc) // INTERVAL_SECONDS
        hi = lo + n_steps
        if 0 <= lo and hi <= len(points):
            sub = points[lo:hi]
            if normalize:
                return np.fromiter(
                    (math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub),
                    dtype=np.float64,
                    count=n_steps,
                )
            return np.fromiter(
                (math.nan if p.load_kw is None else p.load_kw for p in sub),
                dtype=np.float64,
                count=n_steps,
            )
    values = np.full(n_steps, np.nan, dtype=np.float64)
    for pt in points:
        if pt.load_kw is None or pt.timestamp_utc < window_start or pt.timestamp_utc > as_of_utc:
            continue
        idx = (pt.timestamp_utc - window_start) // INTERVAL_SECONDS
        values[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return values


def _build_bucket_index(keys: NDArray[np.intp], n_buckets: int) -> _BucketIndex:
    counts = np.bincount(keys, minlength=n_buckets).astype(np.intp, copy=False)
    max_c = int(counts.max()) if counts.size > 0 else 0
    empty = np.empty(0, dtype=np.intp)
    if max_c == 0 or keys.size == 0:
        return _BucketIndex(n_buckets, 0, False, counts, empty, empty, empty, empty, empty)
    order = np.argsort(keys.astype(np.uint16), kind="stable")
    if bool(np.all(counts == max_c)):
        return _BucketIndex(n_buckets, max_c, True, counts, order, empty, empty, empty, empty)
    ks = keys[order]
    starts = np.empty(n_buckets, dtype=np.intp)
    starts[0] = 0
    np.cumsum(counts[:-1], out=starts[1:])
    dest = ks * max_c + (np.arange(keys.size, dtype=np.intp) - starts[ks])
    valid_rows = np.flatnonzero(counts > 0)
    c_nz = counts[valid_rows]
    return _BucketIndex(n_buckets, max_c, False, counts, order, dest, valid_rows, (c_nz - 1) // 2, c_nz // 2)


def _bucket_sorted_grid(index: _BucketIndex, vals: NDArray[np.float64]) -> NDArray[np.float64]:
    if index.uniform:
        g2 = vals[index.order].reshape(index.n_buckets, index.max_c)
        g2.sort(axis=1)
        return g2
    buf = np.full(index.n_buckets * index.max_c, np.inf, dtype=np.float64)
    buf[index.dest] = vals[index.order]
    g2 = buf.reshape(index.n_buckets, index.max_c)
    g2.sort(axis=1)
    return g2


def _bucket_medians(index: _BucketIndex, vals: NDArray[np.float64]) -> NDArray[np.float64]:
    if index.max_c == 0:
        return np.full(index.n_buckets, np.nan, dtype=np.float64)
    g2 = _bucket_sorted_grid(index, vals)
    if index.uniform:
        lo, hi = (index.max_c - 1) // 2, index.max_c // 2
        return g2[:, lo] if lo == hi else 0.5 * (g2[:, lo] + g2[:, hi])
    out = np.full(index.n_buckets, np.nan, dtype=np.float64)
    out[index.valid_rows] = 0.5 * (g2[index.valid_rows, index.lo] + g2[index.valid_rows, index.hi])
    return out


def _bucket_diurnal_stats(
    index: _BucketIndex, vals: NDArray[np.float64]
) -> tuple[NDArray[np.float64], _DiurnalStats]:
    g2 = _bucket_sorted_grid(index, vals)
    n = index.n_buckets
    lo_val = np.full(n, np.nan, dtype=np.float64)
    hi_val = np.full(n, np.nan, dtype=np.float64)
    prev_val = np.full(n, np.nan, dtype=np.float64)
    next_val = np.full(n, np.nan, dtype=np.float64)
    if index.uniform:
        mid = index.max_c // 2
        lo_val[:] = g2[:, (index.max_c - 1) // 2]
        hi_val[:] = g2[:, mid]
        prev_val[:] = g2[:, max(0, mid - 1)]
        next_val[:] = g2[:, min(index.max_c - 1, mid + 1)]
    else:
        rows = index.valid_rows
        c_nz = index.counts[rows]
        mid_a = c_nz // 2
        lo_val[rows], hi_val[rows] = g2[rows, index.lo], g2[rows, index.hi]
        prev_val[rows] = g2[rows, np.maximum(0, mid_a - 1)]
        next_val[rows] = g2[rows, np.minimum(c_nz - 1, mid_a + 1)]
    raw = 0.5 * (lo_val + hi_val)
    diurnal, center = _fill_and_center_diurnal(raw)
    return diurnal, _DiurnalStats(index.counts, lo_val, hi_val, prev_val, next_val, center)


def _loo_diurnal_at(
    stats: _DiurnalStats | None, slots: NDArray[np.intp], target_res: NDArray[np.float64]
) -> NDArray[np.float64]:
    if stats is None:
        return np.zeros(slots.size, dtype=np.float64)
    cnt = stats.counts[slots]
    lo, hi = stats.lo_val[slots], stats.hi_val[slots]
    prev_v, next_v = stats.prev_val[slots], stats.next_val[slots]
    even_out = np.where(target_res <= lo, hi, lo)
    odd_out = np.where(
        target_res < lo,
        0.5 * (lo + next_v),
        np.where(target_res > lo, 0.5 * (prev_v + lo), 0.5 * (prev_v + next_v)),
    )
    raw_loo = np.where((cnt % 2) == 0, even_out, odd_out)
    return np.where(cnt >= 2, raw_loo - stats.center, 0.0)


def _row_nanmedian(mat: NDArray[np.float64], *, has_nan: bool) -> NDArray[np.float64]:
    n_rows, n_cols = mat.shape
    sorted_m = np.sort(mat, axis=1)
    if not has_nan or not bool(np.isnan(sorted_m[:, -1]).any()):
        lo, hi = (n_cols - 1) // 2, n_cols // 2
        return sorted_m[:, lo] if lo == hi else 0.5 * (sorted_m[:, lo] + sorted_m[:, hi])
    counts = np.sum(~np.isnan(sorted_m), axis=1, dtype=np.intp)
    rows = np.arange(n_rows, dtype=np.intp)
    return np.where(
        counts > 0,
        0.5 * (sorted_m[rows, np.maximum(counts - 1, 0) // 2] + sorted_m[rows, counts // 2]),
        np.nan,
    )


def _prefix_medians(vals: NDArray[np.float64], count: int) -> NDArray[np.float64]:
    idx = np.arange(count, dtype=np.intp)
    tri = np.where(idx[:, None] >= idx[None, :], vals[:count][None, :], np.inf)
    tri.sort(axis=1)
    return 0.5 * (tri[idx, idx // 2] + tri[idx, (idx + 1) // 2])


def _fill_trend_nans(t_blocks: NDArray[np.float64], fallback: float) -> NDArray[np.float64]:
    fin = np.isfinite(t_blocks)
    if not bool(fin.any()):
        return np.full(t_blocks.size, fallback, dtype=np.float64)
    idx = np.maximum.accumulate(np.where(fin, np.arange(t_blocks.size, dtype=np.intp), 0))
    carried = t_blocks[idx]
    return np.where(np.isfinite(carried), carried, fallback)


def _rolling_median_causal(
    values: NDArray[np.float64], window_steps: int, fallback: float, *, has_nan: bool
) -> NDArray[np.float64]:
    n = values.size
    block = 48 if window_steps >= 864 else (12 if window_steps >= 24 else 1)
    pad = (-n) % block
    if pad > 0:
        padded = np.concatenate((np.full(pad, np.nan, dtype=np.float64), values))
        n_blocks = padded.size // block
        block_meds = _row_nanmedian(padded.reshape(n_blocks, block), has_nan=True) if block > 1 else padded
    else:
        n_blocks = n // block
        block_meds = _row_nanmedian(values.reshape(n_blocks, block), has_nan=has_nan) if block > 1 else values
    w_blocks = max(1, (window_steps + block - 1) // block)
    bm_has_nan = has_nan or (pad > 0 and bool(np.isnan(block_meds[0])))
    if w_blocks == 1:
        t_blocks = block_meds.copy()
    elif not bm_has_nan and n_blocks >= w_blocks:
        t_blocks = np.empty(n_blocks, dtype=np.float64)
        t_blocks[: w_blocks - 1] = _prefix_medians(block_meds, w_blocks - 1)
        t_blocks[w_blocks - 1 :] = _row_nanmedian(sliding_window_view(block_meds, w_blocks), has_nan=False)
    else:
        ext = np.concatenate((np.full(w_blocks - 1, np.nan, dtype=np.float64), block_meds))
        t_blocks = _row_nanmedian(sliding_window_view(ext, w_blocks), has_nan=True)
    if bm_has_nan and bool(np.isnan(t_blocks).any()):
        t_blocks = _fill_trend_nans(t_blocks, fallback)
    return np.repeat(t_blocks, block)[pad:] if block > 1 else t_blocks


def _fill_and_center_diurnal(raw: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    obs = np.isfinite(raw)
    if not bool(obs.any()):
        return np.zeros(_SLOTS_PER_DAY, dtype=np.float64), 0.0
    if bool(obs.all()):
        center = float(np.median(raw))
        return raw - center, center
    obs_idx = np.flatnonzero(obs)
    ext_idx = np.concatenate((obs_idx - _SLOTS_PER_DAY, obs_idx, obs_idx + _SLOTS_PER_DAY)).astype(np.float64)
    ext_val = np.tile(raw[obs_idx], 3)
    filled = np.interp(np.arange(_SLOTS_PER_DAY, dtype=np.float64), ext_idx, ext_val)
    center = float(np.median(filled))
    return filled - center, center


def _center_weekly(raw: NDArray[np.float64], dow_eligible: NDArray[np.bool_]) -> NDArray[np.float64]:
    if not bool(dow_eligible.any()):
        return np.zeros_like(raw)
    masked = np.where(dow_eligible[:, None], raw, np.nan)
    has_nan = bool(np.isnan(masked).any())
    hour_med = _row_nanmedian(masked.T, has_nan=has_nan)
    hour_med = np.where(np.isfinite(hour_med), hour_med, 0.0)
    return np.where(np.isfinite(masked), masked - hour_med[None, :], 0.0)


def _polish_iteration(
    y: NDArray[np.float64], yv: NDArray[np.float64], valid: NDArray[np.bool_], has_nan: bool,
    grid: _LocalGrid, tod_idx: _BucketIndex, wk_idx: _BucketIndex, tod_v: NDArray[np.intp],
    wk_v: NDArray[np.intp], trend: NDArray[np.float64], weekly: NDArray[np.float64],
    trend_steps: int, gmed: float, *, capture_stats: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], _DiurnalStats | None, NDArray[np.float64]]:
    tv = trend[valid] if has_nan else trend
    diurnal = np.zeros(_SLOTS_PER_DAY, dtype=np.float64)
    diurnal_stats: _DiurnalStats | None = None
    if grid.n_obs_days >= 2:
        res_d = yv - tv - weekly.ravel()[wk_v]
        if capture_stats:
            diurnal, diurnal_stats = _bucket_diurnal_stats(tod_idx, res_d)
        else:
            diurnal, _ = _fill_and_center_diurnal(_bucket_medians(tod_idx, res_d))
    if bool(grid.dow_eligible.any()):
        w_raw = _bucket_medians(wk_idx, yv - tv - diurnal[tod_v]).reshape(7, grid.n_coarse)
        weekly = _center_weekly(w_raw, grid.dow_eligible)
    next_trend = _rolling_median_causal(
        y - diurnal[grid.tod_slot] - weekly.ravel()[grid.weekly_bucket],
        trend_steps, gmed, has_nan=has_nan,
    )
    return next_trend, diurnal, diurnal_stats, weekly


def _decompose_median_polish(
    y: NDArray[np.float64], valid: NDArray[np.bool_], grid: _LocalGrid, cfg: MstlRemainderConfig
) -> _DecomposedSeries:
    has_nan = not bool(valid.all())
    yv = y[valid] if has_nan else y
    tod_v = grid.tod_slot[valid] if has_nan else grid.tod_slot
    wk_v = grid.weekly_bucket[valid] if has_nan else grid.weekly_bucket
    gmed = float(np.median(yv))
    tod_idx = _build_bucket_index(tod_v, _SLOTS_PER_DAY)
    wk_idx = _build_bucket_index(wk_v, 7 * grid.n_coarse)
    init_steps = min(max(cfg.trend_window_seconds, 7 * _SECONDS_PER_DAY) // INTERVAL_SECONDS, y.size)
    trend_steps = cfg.trend_window_seconds // INTERVAL_SECONDS
    trend = _rolling_median_causal(y, init_steps, gmed, has_nan=has_nan)
    diurnal = np.zeros(_SLOTS_PER_DAY, dtype=np.float64)
    diurnal_stats: _DiurnalStats | None = None
    weekly = np.zeros((7, grid.n_coarse), dtype=np.float64)
    for it in range(cfg.polish_iterations):
        trend, diurnal, diurnal_stats, weekly = _polish_iteration(
            y, yv, valid, has_nan, grid, tod_idx, wk_idx, tod_v, wk_v, trend, weekly,
            trend_steps, gmed, capture_stats=(it == cfg.polish_iterations - 1),
        )
    w_flat = weekly.ravel()
    remainder = y - trend - diurnal[grid.tod_slot] - w_flat[grid.weekly_bucket]
    return _DecomposedSeries(y, trend, diurnal, diurnal_stats, w_flat, remainder, tod_idx, valid)


def _compute_diurnal_sigma(decomp: _DecomposedSeries, grid: _LocalGrid) -> NDArray[np.float64]:
    has_nan = not bool(decomp.valid.all())
    rem_v = decomp.remainder[decomp.valid] if has_nan else decomp.remainder
    tod_v = grid.tod_slot[decomp.valid] if has_nan else grid.tod_slot
    med_r = _bucket_medians(decomp.tod_index, rem_v)
    mad_r = _bucket_medians(decomp.tod_index, np.abs(rem_v - med_r[tod_v]))
    neigh = np.column_stack((np.roll(mad_r, 1), mad_r, np.roll(mad_r, -1)))
    sigma_raw = _MAD_TO_SIGMA * _row_nanmedian(neigh, has_nan=bool(np.isnan(mad_r).any()))
    good = np.isfinite(sigma_raw) & (sigma_raw > 0.0)
    if not bool(good.any()):
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    sigma_global = float(np.median(sigma_raw[good]))
    if sigma_global <= _SIGMA_FLOOR:
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    floor = max(_SIGMA_FLOOR_RATIO * sigma_global, _SIGMA_FLOOR)
    return np.where(np.isfinite(sigma_raw), np.maximum(sigma_raw, floor), sigma_global)


def _weighted_conformal_quantile(
    u: NDArray[np.float64], age_seconds: NDArray[np.float64], target_quantile: float, half_life_seconds: int
) -> tuple[float, float]:
    weights = np.exp(-math.log(2.0) * (age_seconds / float(half_life_seconds)))
    return weighted_linear_quantile(u, weights, target_quantile), weighted_effective_sample_size(weights)


def _calibrate_remainder_errors(
    decomp: _DecomposedSeries,
    grid: _LocalGrid,
    sigma_tod: NDArray[np.float64],
    cfg: MstlRemainderConfig,
    h_eff_steps: int,
    target_quantile: float,
) -> tuple[float, int, float] | None:
    n_steps = decomp.remainder.size
    max_s = (n_steps - 1) - h_eff_steps
    if max_s < 0:
        return None
    stride_steps = cfg.calibration_stride_seconds // INTERVAL_SECONDS
    s_idx = np.arange(max_s % stride_steps, max_s + 1, stride_steps, dtype=np.intp)
    t_idx = s_idx + h_eff_steps
    ok = decomp.valid[s_idx] & decomp.valid[t_idx]
    s_idx, t_idx = s_idx[ok], t_idx[ok]
    if s_idx.size < cfg.min_calibration_samples:
        return None
    phi_h = cfg.phi**h_eff_steps
    t_slots = grid.tod_slot[t_idx]
    w_targ = decomp.weekly[grid.weekly_bucket[t_idx]]
    d_loo = _loo_diurnal_at(decomp.diurnal_stats, t_slots, decomp.y[t_idx] - decomp.trend[t_idx] - w_targ)
    y_hat = decomp.trend[s_idx] + d_loo + w_targ + phi_h * decomp.remainder[s_idx]
    e_s = decomp.y[t_idx] - y_hat
    u_s = e_s / sigma_tod[t_slots]
    age_s = ((n_steps - 1) - t_idx).astype(np.float64) * INTERVAL_SECONDS
    q_u, n_eff = _weighted_conformal_quantile(u_s, age_s, target_quantile, cfg.weight_half_life_seconds)
    return q_u, int(u_s.size), n_eff


def _resolve_config(config: MstlRemainderConfig | None, overrides: Mapping[str, object]) -> MstlRemainderConfig:
    if config is not None and not isinstance(config, MstlRemainderConfig):
        raise TypeError(f"config must be MstlRemainderConfig, got {type(config).__name__}")
    base = config if config is not None else MstlRemainderConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown MstlRemainderConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return MstlRemainderConfig.from_dict(merged)


def _format_metadata(
    t_kw: float, d_kw: float, w_kw: float, ar_kw: float, margin_kw: float,
    n_cal: int, n_eff: float, staleness: int, source_ts: int,
) -> tuple[tuple[str, str], ...]:
    return (
        ("trend_kw", f"{t_kw:.6f}"), ("diurnal_kw", f"{d_kw:.6f}"),
        ("weekly_kw", f"{w_kw:.6f}"), ("ar_remainder_kw", f"{ar_kw:.6f}"),
        ("conformal_margin_kw", f"{margin_kw:.6f}"), ("calibration_samples", str(n_cal)),
        ("n_eff", f"{n_eff:.2f}"), ("staleness_seconds", str(staleness)),
        ("source_timestamp_utc", str(source_ts)),
    )


class MstlRemainderForecaster(Forecaster):

    def __init__(self, config: MstlRemainderConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._spec = ForecasterSpec(
            name=MSTL_REMAINDER_MODEL_NAME,
            version=MSTL_REMAINDER_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description=(
                "Pure-numpy iterative local-time median-polish (trend + diurnal + weekly) "
                "with AR(1) remainder decay and diurnal-MAD conformal calibration."
            ),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> MstlRemainderConfig:
        return self._config

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, latest: HistoryPoint,
        decomp: _DecomposedSeries, sigma_tod: NDArray[np.float64], latest_idx: int,
        h_eff_steps: int, cal: tuple[float, int, float], tz: ZoneInfo,
    ) -> Forecast:
        cfg = self._config
        target_tod, target_weekly = _project_target_slot(
            request.target_utc, cfg.weekly_coarse_seconds // INTERVAL_SECONDS, tz
        )
        q_u, n_cal, n_eff = cal
        use_norm = effective_normalize_by_active_entities(cfg.normalize_by_active_entities, context)
        scale = float(latest.active_entities) if use_norm else 1.0
        t_kw = float(decomp.trend[latest_idx]) * scale
        d_kw = float(decomp.diurnal[target_tod]) * scale
        w_kw = float(decomp.weekly[target_weekly]) * scale
        ar_kw = (cfg.phi**h_eff_steps) * float(decomp.remainder[latest_idx]) * scale
        margin_kw = q_u * float(sigma_tod[target_tod]) * scale
        metadata = _format_metadata(
            t_kw, d_kw, w_kw, ar_kw, margin_kw, n_cal, n_eff,
            request.origin_utc - latest.timestamp_utc, latest.timestamp_utc,
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            t_kw + d_kw + w_kw + ar_kw + margin_kw, self._spec.name, self._spec.version, metadata=metadata,
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        cfg = self._config
        if request.origin_utc - latest.timestamp_utc > cfg.max_staleness_seconds:
            return None
        window_start = max(context.target.start_utc, context.as_of_utc + INTERVAL_SECONDS - cfg.lookback_seconds)
        if latest.timestamp_utc < window_start:
            return None
        use_norm = effective_normalize_by_active_entities(cfg.normalize_by_active_entities, context)
        y = _extract_window_values(context.target.points, window_start, context.as_of_utc, use_norm)
        valid = np.isfinite(y)
        if int(valid.sum()) < cfg.min_calibration_samples:
            return None
        tz = ZoneInfo(context.timezone)
        grid = _build_local_grid(window_start, y.size, valid, cfg.weekly_coarse_seconds // INTERVAL_SECONDS, tz)
        decomp = _decompose_median_polish(y, valid, grid, cfg)
        sigma_tod = _compute_diurnal_sigma(decomp, grid)
        h_eff_steps = (request.target_utc - latest.timestamp_utc) // INTERVAL_SECONDS
        cal = _calibrate_remainder_errors(decomp, grid, sigma_tod, cfg, h_eff_steps, request.target_quantile)
        if cal is None:
            return None
        latest_idx = (latest.timestamp_utc - window_start) // INTERVAL_SECONDS
        return self._build_forecast(context, request, latest, decomp, sigma_tod, latest_idx, h_eff_steps, cal, tz)


class MstlRemainderCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return MSTL_REMAINDER_MODEL_NAME

    @property
    def model_version(self) -> str:
        return MSTL_REMAINDER_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return MSTL_REMAINDER_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, MstlRemainderForecaster):
            raise TypeError(f"Expected MstlRemainderForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": MSTL_REMAINDER_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> MstlRemainderForecaster:
        if manifest.format_version != MSTL_REMAINDER_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != MSTL_REMAINDER_FORMAT_VERSION:
            raise ValueError(f"Invalid MstlRemainderForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid MstlRemainderConfig payload: {raw_cfg!r}")
        return MstlRemainderForecaster(config=MstlRemainderConfig.from_dict(raw_cfg))


def _build_mstl_remainder(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return MstlRemainderForecaster()
    return MstlRemainderForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=MstlRemainderForecaster().spec,
    factory=_build_mstl_remainder,
    codecs=(MstlRemainderCodec(),),
)
