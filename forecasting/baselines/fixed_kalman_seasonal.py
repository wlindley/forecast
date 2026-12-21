from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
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
    DEFAULT_GPD_XI_MAX,
    compute_smoothed_tod_sigma,
    shrink_gpd_shape,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    SeriesHistory,
    effective_normalize_by_active_entities,
    require_aligned_span,
)

FIXED_KALMAN_SEASONAL_MODEL_NAME = "fixed_kalman_seasonal"
FIXED_KALMAN_SEASONAL_MODEL_VERSION = "1"
FIXED_KALMAN_SEASONAL_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_TOTAL_BUCKETS = 2 * _SLOTS_PER_DAY
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_MIN_BUCKET_SAMPLES = 3
_MAD_SCALE = 1.4826
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SIGMA_EPS = 1e-9
_BLOCK_SIZE = 24
_SS_TOL = 1e-10
_MIN_GPD_EXCEEDANCES = 8
_MIN_GPD_FIT_COUNT = 5
_MIN_GPD_XI = -0.25
_MAX_GPD_XI = DEFAULT_GPD_XI_MAX


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


@dataclass(frozen=True)
class FixedKalmanSeasonalConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 14_400
    phi: float = 0.90
    level_snr: float = 0.25
    slope_snr: float = 0.02
    burn_in_seconds: int = 3_600
    innovation_stride_seconds: int = 1_800
    min_calibration_samples: int = 12
    tail_threshold_quantile: float = 0.90
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        self._validate_spans()
        self._validate_filter_and_tail()

    def _validate_spans(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        burn = require_aligned_span(self.burn_in_seconds, "burn_in_seconds", allow_zero=True)
        require_aligned_span(self.innovation_stride_seconds, "innovation_stride_seconds", allow_zero=False)
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        if burn >= lb:
            raise ValueError(f"burn_in_seconds ({burn}) must be < lookback_seconds ({lb})")
        min_cal = require_pos_int(self.min_calibration_samples, "min_calibration_samples")
        if min_cal < 3:
            raise ValueError(f"min_calibration_samples must be >= 3, got {min_cal}")

    def _validate_filter_and_tail(self) -> None:
        phi_val = require_finite_float(self.phi, "phi")
        if not (0.0 <= phi_val < 1.0):
            raise ValueError(f"phi must be in [0.0, 1.0), got {phi_val!r}")
        lvl = require_finite_float(self.level_snr, "level_snr")
        if lvl <= 0.0:
            raise ValueError(f"level_snr must be > 0.0, got {lvl!r}")
        slp = require_finite_float(self.slope_snr, "slope_snr")
        if slp < 0.0:
            raise ValueError(f"slope_snr must be >= 0.0, got {slp!r}")
        tq = require_finite_float(self.tail_threshold_quantile, "tail_threshold_quantile")
        if not (0.5 < tq < 0.99):
            raise ValueError(f"tail_threshold_quantile must be in (0.5, 0.99), got {tq!r}")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        object.__setattr__(self, "phi", phi_val)
        object.__setattr__(self, "level_snr", lvl)
        object.__setattr__(self, "slope_snr", slp)
        object.__setattr__(self, "tail_threshold_quantile", tq)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FixedKalmanSeasonalConfig:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid FixedKalmanSeasonalConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FixedKalmanSeasonalConfig))


@dataclass(frozen=True, slots=True)
class _BucketStats:

    counts: NDArray[np.intp]
    lo_val: NDArray[np.float64]
    hi_val: NDArray[np.float64]
    prev_val: NDArray[np.float64]
    next_val: NDArray[np.float64]
    medians: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _SeasonalProfile:

    profile: NDArray[np.float64]
    bucket_stats: _BucketStats
    tod_stats: _BucketStats | None
    global_median: float


@dataclass(frozen=True, slots=True)
class _KalmanKernel:

    phi: float
    phi2: float
    level_snr: float
    slope_snr: float
    p00_ss: float
    p01_ss: float
    p11_ss: float
    w_l_t: NDArray[np.float64]
    w_b_t: NDArray[np.float64]
    p_l0: NDArray[np.float64]
    p_l1: NDArray[np.float64]
    p_b0: NDArray[np.float64]
    p_b1: NDArray[np.float64]
    a00: float
    a01: float
    a10: float
    a11: float


@dataclass(frozen=True, slots=True)
class _KalmanTrace:

    first_valid: int
    levels: NDArray[np.float64]
    slopes: NDArray[np.float64]
    p00: NDArray[np.float64]
    p01: NDArray[np.float64]
    p11: NDArray[np.float64]


def _solve_steady_state(phi: float, level_snr: float, slope_snr: float) -> tuple[float, float, float, float, float]:
    phi2 = phi * phi
    p00, p01, p11 = 1.0, 0.0, slope_snr / (1.0 - phi2)
    k0 = k1 = 0.0
    for _ in range(512):
        p00_p = p00 + 2.0 * phi * p01 + phi2 * p11 + level_snr
        p01_p = phi * (p01 + phi * p11)
        p11_p = phi2 * p11 + slope_snr
        inv_s = 1.0 / (p00_p + 1.0)
        k0, k1 = p00_p * inv_s, p01_p * inv_s
        n00, n01, n11 = p00_p * inv_s, p01_p * inv_s, max(0.0, p11_p - k1 * p01_p)
        if abs(n00 - p00) + abs(n01 - p01) + abs(n11 - p11) < 1e-14:
            return n00, n01, n11, k0, k1
        p00, p01, p11 = n00, n01, n11
    return p00, p01, p11, k0, k1


def _build_kalman_kernel(phi: float, level_snr: float, slope_snr: float) -> _KalmanKernel:
    p00_ss, p01_ss, p11_ss, k0, k1 = _solve_steady_state(phi, level_snr, slope_snr)
    a_mat = np.array([[1.0 - k0, (1.0 - k0) * phi], [-k1, phi * (1.0 - k1)]], dtype=np.float64)
    powers = np.empty((_BLOCK_SIZE + 1, 2, 2), dtype=np.float64)
    powers[0] = np.eye(2, dtype=np.float64)
    for j in range(1, _BLOCK_SIZE + 1):
        powers[j] = powers[j - 1] @ a_mat
    ak = powers[:_BLOCK_SIZE] @ np.array([k0, k1], dtype=np.float64)
    idx = np.arange(_BLOCK_SIZE, dtype=np.intp)
    diff = idx[:, None] - idx[None, :]
    mask = diff >= 0
    safe_diff = np.maximum(diff, 0)
    w_l_t = np.ascontiguousarray(np.where(mask, ak[safe_diff, 0], 0.0).T)
    w_b_t = np.ascontiguousarray(np.where(mask, ak[safe_diff, 1], 0.0).T)
    ab = powers[_BLOCK_SIZE]
    return _KalmanKernel(
        phi, phi * phi, level_snr, slope_snr, p00_ss, p01_ss, p11_ss,
        w_l_t, w_b_t,
        powers[1:, 0, 0].copy(), powers[1:, 0, 1].copy(), powers[1:, 1, 0].copy(), powers[1:, 1, 1].copy(),
        float(ab[0, 0]), float(ab[0, 1]), float(ab[1, 0]), float(ab[1, 1]),
    )


def _utc_offset_seconds(ts: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts + _utc_offset_seconds(ts, tz)
    tod_slot = (local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS
    day_type = 1 if ((local_sec // _SECONDS_PER_DAY) + 3) % 7 >= 5 else 0
    return day_type * _SLOTS_PER_DAY + tod_slot, tod_slot


def _local_slots_grid(start_utc: int, n_steps: int, tz: ZoneInfo) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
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
            offsets[pos:hi], offsets[hi : nxt + 1] = prev_off, nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    local_sec = start_utc + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    tod_slots = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    day_types = ((local_day + 3) % 7 >= 5).astype(np.intp)
    return day_types * _SLOTS_PER_DAY + tod_slots, tod_slots


def _extract_dense_window(
    history: SeriesHistory, as_of_utc: int, lookback_seconds: int, normalize: bool
) -> tuple[int, NDArray[np.float64]]:
    win_start = max(history.start_utc, as_of_utc + INTERVAL_SECONDS - lookback_seconds)
    n_steps = (as_of_utc - win_start) // INTERVAL_SECONDS + 1
    pts = history.points
    if (
        len(pts) >= n_steps
        and pts[0].timestamp_utc <= win_start
        and (pts[-1].timestamp_utc - pts[0].timestamp_utc) == (len(pts) - 1) * INTERVAL_SECONDS
    ):
        lo = (win_start - pts[0].timestamp_utc) // INTERVAL_SECONDS
        if 0 <= lo and lo + n_steps <= len(pts):
            sub = pts[lo : lo + n_steps]
            gen = (
                (math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub)
                if normalize
                else (math.nan if p.load_kw is None else p.load_kw for p in sub)
            )
            return win_start, np.fromiter(gen, dtype=np.float64, count=n_steps)
    values = np.full(n_steps, np.nan, dtype=np.float64)
    for pt in pts:
        if pt.load_kw is not None and win_start <= pt.timestamp_utc <= as_of_utc:
            values[(pt.timestamp_utc - win_start) // INTERVAL_SECONDS] = (
                pt.load_kw / pt.active_entities if normalize else pt.load_kw
            )
    return win_start, values


def _compute_bucket_stats(keys: NDArray[np.intp], values: NDArray[np.float64], n_buckets: int) -> _BucketStats:
    valid = np.isfinite(values)
    k, v = (keys, values) if bool(np.all(valid)) else (keys[valid], values[valid])
    counts = np.bincount(k, minlength=n_buckets).astype(np.intp, copy=False)
    lo_val = np.full(n_buckets, np.nan, dtype=np.float64)
    hi_val = np.full(n_buckets, np.nan, dtype=np.float64)
    prev_val = np.full(n_buckets, np.nan, dtype=np.float64)
    next_val = np.full(n_buckets, np.nan, dtype=np.float64)
    if k.size > 0:
        order = np.argsort(k.astype(np.uint16), kind="stable")
        ks, vs = k[order], v[order]
        starts = np.empty(n_buckets, dtype=np.intp)
        starts[0] = 0
        np.cumsum(counts[:-1], out=starts[1:])
        max_c = int(counts.max())
        grid = np.full(n_buckets * max_c, np.inf, dtype=np.float64)
        grid[ks * max_c + (np.arange(k.size, dtype=np.intp) - starts[ks])] = vs
        g2 = grid.reshape(n_buckets, max_c)
        g2.sort(axis=1)
        rows = np.flatnonzero(counts > 0)
        c_nz = counts[rows]
        mid = c_nz // 2
        lo_val[rows], hi_val[rows] = g2[rows, (c_nz - 1) // 2], g2[rows, mid]
        prev_val[rows], next_val[rows] = g2[rows, np.maximum(0, mid - 1)], g2[rows, np.minimum(c_nz - 1, mid + 1)]
    return _BucketStats(counts, lo_val, hi_val, prev_val, next_val, 0.5 * (lo_val + hi_val))


def _build_seasonal_profile(
    buckets: NDArray[np.intp], tod_slots: NDArray[np.intp], values: NDArray[np.float64]
) -> _SeasonalProfile:
    bucket_stats = _compute_bucket_stats(buckets, values, _TOTAL_BUCKETS)
    if bool(np.all(bucket_stats.counts >= _MIN_BUCKET_SAMPLES)):
        return _SeasonalProfile(bucket_stats.medians, bucket_stats, None, 0.0)
    global_med = float(np.nanmedian(values))
    tod_stats = _compute_bucket_stats(tod_slots, values, _SLOTS_PER_DAY)
    tod_filled = np.where(tod_stats.counts >= _MIN_BUCKET_SAMPLES, tod_stats.medians, global_med)
    profile = np.where(
        bucket_stats.counts >= _MIN_BUCKET_SAMPLES,
        bucket_stats.medians,
        np.concatenate((tod_filled, tod_filled)),
    )
    return _SeasonalProfile(profile, bucket_stats, tod_stats, global_med)


def _loo_medians(stats: _BucketStats, keys: NDArray[np.intp], vals: NDArray[np.float64]) -> NDArray[np.float64]:
    cnt = stats.counts[keys]
    lo, hi = stats.lo_val[keys], stats.hi_val[keys]
    prev_v, next_v = stats.prev_val[keys], stats.next_val[keys]
    even_out = np.where(vals <= lo, hi, lo)
    odd_out = np.where(
        vals < lo, 0.5 * (lo + next_v), np.where(vals > lo, 0.5 * (prev_v + lo), 0.5 * (prev_v + next_v))
    )
    return np.where(cnt >= _MIN_BUCKET_SAMPLES, np.where((cnt % 2) == 0, even_out, odd_out), np.nan)


def _loo_target_seasonal(
    seasonal: _SeasonalProfile,
    target_buckets: NDArray[np.intp],
    target_tods: NDArray[np.intp],
    target_vals: NDArray[np.float64],
) -> NDArray[np.float64]:
    s_targ = _loo_medians(seasonal.bucket_stats, target_buckets, target_vals)
    if seasonal.tod_stats is None:
        return s_targ
    loo_t = _loo_medians(seasonal.tod_stats, target_tods, target_vals)
    return np.where(np.isfinite(s_targ), s_targ, np.where(np.isfinite(loo_t), loo_t, seasonal.global_median))


def _estimate_obs_sigma(residuals: NDArray[np.float64]) -> float:
    if residuals.size >= 2:
        diffs = residuals[1:] - residuals[:-1]
        finite_d = diffs[np.isfinite(diffs)]
        if finite_d.size >= 2:
            med_d = float(np.median(finite_d))
            sigma = _MAD_SCALE * _INV_SQRT2 * float(np.median(np.abs(finite_d - med_d)))
            if sigma > _SIGMA_EPS:
                return sigma
    finite_r = residuals[np.isfinite(residuals)]
    if finite_r.size < 2:
        return 0.0
    med_r = float(np.median(finite_r))
    sigma_r = _MAD_SCALE * float(np.median(np.abs(finite_r - med_r)))
    if sigma_r > _SIGMA_EPS:
        return sigma_r
    std_r = float(np.std(finite_r))
    return std_r if std_r > _SIGMA_EPS else 0.0


def _lti_block_scan(
    r_seg: NDArray[np.float64], l0: float, b0: float, kernel: _KalmanKernel
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    m = r_seg.size
    n_blocks = (m + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    pad = n_blocks * _BLOCK_SIZE - m
    r_mat = (np.pad(r_seg, (0, pad)) if pad else r_seg).reshape(n_blocks, _BLOCK_SIZE)
    fl = r_mat @ kernel.w_l_t
    fb = r_mat @ kernel.w_b_t
    fl_end, fb_end = fl[:, -1].tolist(), fb[:, -1].tolist()
    init_l, init_b = [0.0] * n_blocks, [0.0] * n_blocks
    cl, cb = l0, b0
    a00, a01, a10, a11 = kernel.a00, kernel.a01, kernel.a10, kernel.a11
    for bi in range(n_blocks):
        init_l[bi], init_b[bi] = cl, cb
        cl, cb = a00 * cl + a01 * cb + fl_end[bi], a10 * cl + a11 * cb + fb_end[bi]
    il = np.asarray(init_l, dtype=np.float64)[:, None]
    ib = np.asarray(init_b, dtype=np.float64)[:, None]
    out_l = (fl + il * kernel.p_l0[None, :] + ib * kernel.p_l1[None, :]).ravel()[:m]
    out_b = (fb + il * kernel.p_b0[None, :] + ib * kernel.p_b1[None, :]).ravel()[:m]
    return out_l, out_b


def _kalman_scalar_step(
    obs: float,
    l_val: float,
    b_val: float,
    p00: float,
    p01: float,
    p11: float,
    kernel: _KalmanKernel,
) -> tuple[float, float, float, float, float]:
    phi, phi2 = kernel.phi, kernel.phi2
    l_p = l_val + phi * b_val
    b_p = phi * b_val
    p00_p = p00 + 2.0 * phi * p01 + phi2 * p11 + kernel.level_snr
    p01_p = phi * (p01 + phi * p11)
    p11_p = phi2 * p11 + kernel.slope_snr
    if obs != obs:
        return l_p, b_p, p00_p, p01_p, p11_p
    inv_s = 1.0 / (p00_p + 1.0)
    k0, k1 = p00_p * inv_s, p01_p * inv_s
    err = obs - l_p
    n11 = p11_p - k1 * p01_p
    return l_p + k0 * err, b_p + k1 * err, p00_p * inv_s, p01_p * inv_s, n11 if n11 > 0.0 else 0.0


def _run_kalman_filter(residuals: NDArray[np.float64], kernel: _KalmanKernel) -> _KalmanTrace:
    n = residuals.size
    finite = np.isfinite(residuals)
    i0 = int(np.argmax(finite))
    buf = np.full((5, n), np.nan, dtype=np.float64)
    levels, slopes, p00_arr, p01_arr, p11_arr = buf[0], buf[1], buf[2], buf[3], buf[4]
    l_val, b_val, p00, p01, p11 = float(residuals[i0]), 0.0, 1.0, 0.0, kernel.slope_snr / (1.0 - kernel.phi2)
    levels[i0], slopes[i0], p00_arr[i0], p01_arr[i0], p11_arr[i0] = l_val, b_val, p00, p01, p11
    nan_pos = np.flatnonzero(~finite)
    nan_ptr = int(np.searchsorted(nan_pos, i0 + 1, side="left"))
    i = i0 + 1
    while i < n:
        next_nan = int(nan_pos[nan_ptr]) if nan_ptr < nan_pos.size else n
        at_ss = abs(p00 - kernel.p00_ss) + abs(p01 - kernel.p01_ss) + abs(p11 - kernel.p11_ss) < _SS_TOL
        if at_ss and next_nan - i >= _BLOCK_SIZE:
            ol, ob = _lti_block_scan(residuals[i:next_nan], l_val, b_val, kernel)
            levels[i:next_nan], slopes[i:next_nan] = ol, ob
            p00_arr[i:next_nan], p01_arr[i:next_nan], p11_arr[i:next_nan] = kernel.p00_ss, kernel.p01_ss, kernel.p11_ss
            l_val, b_val, p00, p01, p11 = float(ol[-1]), float(ob[-1]), kernel.p00_ss, kernel.p01_ss, kernel.p11_ss
            i = next_nan
            continue
        if i == next_nan:
            nan_ptr += 1
        l_val, b_val, p00, p01, p11 = _kalman_scalar_step(float(residuals[i]), l_val, b_val, p00, p01, p11, kernel)
        levels[i], slopes[i], p00_arr[i], p01_arr[i], p11_arr[i] = l_val, b_val, p00, p01, p11
        i += 1
    return _KalmanTrace(i0, levels, slopes, p00_arr, p01_arr, p11_arr)


def _horizon_constants(phi: float, level_snr: float, slope_snr: float, h_steps: int) -> tuple[float, float]:
    if phi == 0.0:
        return 0.0, float(h_steps) * level_snr + 1.0
    inv_one_minus = 1.0 / (1.0 - phi)
    a_h = phi * (1.0 - phi**h_steps) * inv_one_minus
    js = np.arange(1, h_steps, dtype=np.float64)
    a_j = phi * (1.0 - np.power(phi, js)) * inv_one_minus
    c_h = float(h_steps) * level_snr + slope_snr * float(np.sum(a_j * a_j)) + 1.0
    return a_h, c_h


def _pwm_gpd_upper_quantile(z: NDArray[np.float64], target_quantile: float, tail_q: float) -> float:
    n = z.size
    emp_val = float(np.quantile(z, target_quantile))
    if target_quantile <= tail_q:
        return emp_val
    eff_tail_q = min(tail_q, max(0.5, 1.0 - _MIN_GPD_EXCEEDANCES / n))
    if target_quantile <= eff_tail_q:
        return emp_val
    u = float(np.quantile(z, eff_tail_q))
    exc = np.sort(z[z > u] - u)
    m = exc.size
    if m < _MIN_GPD_FIT_COUNT:
        return emp_val
    a0 = float(np.mean(exc))
    if a0 <= 1e-12:
        return emp_val
    p = (np.arange(1, m + 1, dtype=np.float64) - 0.35) / m
    a1 = float(np.mean((1.0 - p) * exc))
    denom = a0 - 2.0 * a1
    if denom <= 1e-12:
        return emp_val
    xi = shrink_gpd_shape(2.0 - a0 / denom, int(m), _MIN_GPD_XI, _MAX_GPD_XI)
    beta = a0 * (1.0 - xi)
    if beta <= 1e-12:
        return emp_val
    r = (1.0 - target_quantile) / (1.0 - eff_tail_q)
    return u - beta * math.log(r) if abs(xi) < 1e-6 else u + (beta / xi) * (r ** (-xi) - 1.0)


def _select_calibration_pairs(
    values: NDArray[np.float64], first_valid: int, h_steps: int, cfg: FixedKalmanSeasonalConfig
) -> tuple[NDArray[np.intp], NDArray[np.intp]] | None:
    max_s = values.size - 1 - h_steps
    min_s = first_valid + cfg.burn_in_seconds // INTERVAL_SECONDS
    if max_s < min_s:
        return None
    stride = cfg.innovation_stride_seconds // INTERVAL_SECONDS
    count = (max_s - min_s) // stride + 1
    origins = max_s - np.arange(count - 1, -1, -1, dtype=np.intp) * stride
    targets = origins + h_steps
    last_valid = np.maximum.accumulate(np.where(np.isfinite(values), np.arange(values.size, dtype=np.intp), -1))
    max_stale_steps = cfg.max_staleness_seconds // INTERVAL_SECONDS
    keep = np.isfinite(values[targets]) & ((origins - last_valid[origins]) <= max_stale_steps)
    origins, targets = origins[keep], targets[keep]
    if origins.size < cfg.min_calibration_samples:
        return None
    return origins, targets


def _calibrate_innovations(
    values: NDArray[np.float64], buckets: NDArray[np.intp], tod_slots: NDArray[np.intp],
    seasonal: _SeasonalProfile, trace: _KalmanTrace, sigma_obs: float,
    h_steps: int, a_h: float, c_h: float, cfg: FixedKalmanSeasonalConfig, target_quantile: float,
) -> tuple[NDArray[np.float64], float, int] | None:
    selected = _select_calibration_pairs(values, trace.first_valid, h_steps, cfg)
    if selected is None:
        return None
    origins, targets = selected
    if sigma_obs <= 0.0:
        return np.zeros(_SLOTS_PER_DAY, dtype=np.float64), 0.0, int(origins.size)
    r_targ = values[targets] - _loo_target_seasonal(seasonal, buckets[targets], tod_slots[targets], values[targets])
    r_hat = trace.levels[origins] + a_h * trace.slopes[origins]
    p_norm = trace.p00[origins] + 2.0 * a_h * trace.p01[origins] + (a_h * a_h) * trace.p11[origins] + c_h
    raw_err = r_targ - r_hat
    raw_tod, sigma_global = compute_smoothed_tod_sigma(
        raw_err, tod_slots[targets], stride_steps=cfg.innovation_stride_seconds // INTERVAL_SECONDS,
    )
    tod_mult = raw_tod / sigma_global if sigma_global > 0.0 else np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    sigma_tod = sigma_obs * tod_mult
    z = raw_err / (sigma_tod[tod_slots[targets]] * np.sqrt(np.maximum(p_norm, 1.0)))
    return sigma_tod, _pwm_gpd_upper_quantile(z, target_quantile, cfg.tail_threshold_quantile), int(z.size)


def _resolve_config(
    config: FixedKalmanSeasonalConfig | None, overrides: Mapping[str, object]
) -> FixedKalmanSeasonalConfig:
    if config is not None and not isinstance(config, FixedKalmanSeasonalConfig):
        raise TypeError(f"config must be FixedKalmanSeasonalConfig, got {type(config).__name__}")
    base = config if config is not None else FixedKalmanSeasonalConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown parameters for {FIXED_KALMAN_SEASONAL_MODEL_NAME} forecaster: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return FixedKalmanSeasonalConfig.from_dict(merged)


class FixedKalmanSeasonalForecaster(Forecaster):

    def __init__(self, config: FixedKalmanSeasonalConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._kernel = _build_kalman_kernel(self._config.phi, self._config.level_snr, self._config.slope_snr)
        self._spec = ForecasterSpec(
            name=FIXED_KALMAN_SEASONAL_MODEL_NAME,
            version=FIXED_KALMAN_SEASONAL_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Deseasonalized 2-state damped local linear trend Kalman filter with tail innovation calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FixedKalmanSeasonalConfig:
        return self._config

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, tz: ZoneInfo,
        seasonal: _SeasonalProfile, trace: _KalmanTrace, sigma_tod: NDArray[np.float64],
        a_h: float, c_h: float, z_q: float, n_cal: int,
        scale: float, source_ts: int, staleness: int,
    ) -> Forecast:
        target_bucket, target_tod = _local_slot_for_ts(request.target_utc, tz)
        seas_target = float(seasonal.profile[target_bucket])
        r_hat = float(trace.levels[-1] + a_h * trace.slopes[-1])
        p_norm = float(trace.p00[-1] + 2.0 * a_h * trace.p01[-1] + (a_h * a_h) * trace.p11[-1] + c_h)
        sigma_target = float(sigma_tod[target_tod])
        pred_std = sigma_target * math.sqrt(max(p_norm, 1.0))
        meta = (
            ("source_timestamp_utc", str(source_ts)), ("staleness_seconds", str(staleness)),
            ("seasonal_kw", f"{seas_target * scale:.6f}"), ("kalman_residual_kw", f"{r_hat * scale:.6f}"),
            ("predictive_std_kw", f"{pred_std * scale:.6f}"), ("innovation_quantile", f"{z_q:.6f}"),
            ("calibration_samples", str(n_cal)), ("sigma_obs_kw", f"{sigma_target * scale:.6f}"),
            ("sigma_tod_kw", f"{sigma_target * scale:.6f}"),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            (seas_target + r_hat + pred_std * z_q) * scale, self._spec.name, self._spec.version, meta,
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        use_norm = effective_normalize_by_active_entities(self._config.normalize_by_active_entities, context)
        scale = float(latest.active_entities) if use_norm else 1.0
        win_start, values = _extract_dense_window(
            context.target, context.as_of_utc, self._config.lookback_seconds, use_norm
        )
        tz = ZoneInfo(context.timezone)
        buckets, tod_slots = _local_slots_grid(win_start, values.size, tz)
        seasonal = _build_seasonal_profile(buckets, tod_slots, values)
        residuals = values - seasonal.profile[buckets]
        sigma_obs = _estimate_obs_sigma(residuals)
        trace = _run_kalman_filter(residuals, self._kernel)
        h_eff = (request.target_utc - context.as_of_utc) // INTERVAL_SECONDS
        a_h, c_h = _horizon_constants(self._config.phi, self._config.level_snr, self._config.slope_snr, h_eff)
        calibrated = _calibrate_innovations(
            values, buckets, tod_slots, seasonal, trace, sigma_obs, h_eff, a_h, c_h, self._config, request.target_quantile
        )
        if calibrated is None:
            return None
        sigma_tod, z_q, n_cal = calibrated
        return self._build_forecast(
            context, request, tz, seasonal, trace, sigma_tod, a_h, c_h, z_q, n_cal, scale, latest.timestamp_utc, staleness
        )


class FixedKalmanSeasonalCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FIXED_KALMAN_SEASONAL_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FIXED_KALMAN_SEASONAL_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FIXED_KALMAN_SEASONAL_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FixedKalmanSeasonalForecaster):
            raise TypeError(f"Expected FixedKalmanSeasonalForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.config.to_dict(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FixedKalmanSeasonalForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid FixedKalmanSeasonalForecaster payload: {data!r}")
        return FixedKalmanSeasonalForecaster(config=FixedKalmanSeasonalConfig.from_dict(data))


def _build_fixed_kalman_seasonal(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return FixedKalmanSeasonalForecaster()
    return FixedKalmanSeasonalForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=FixedKalmanSeasonalForecaster().spec,
    factory=_build_fixed_kalman_seasonal,
    codecs=(FixedKalmanSeasonalCodec(),),
)
