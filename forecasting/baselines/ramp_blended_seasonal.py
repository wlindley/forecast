"""Training-free ramp-blended seasonal forecaster with residual quantile calibration.

User docs:
    Construct `RampBlendedSeasonalForecaster(...)` to forecast short-to-medium
    horizons without offline training (`ModelKind.DIRECT`). At each `predict()`
    call, it estimates a robust Theil-Sen short-term ramp, projects a damped
    ramp blended smoothly into a level-shifted local-timezone weekday/weekend
    seasonal profile, and applies causal recency-weighted residual quantile
    calibration. Persist with `RampBlendedSeasonalCodec` via `ForecasterStore`.

Maintainer docs:
    Depends strictly on stdlib, `numpy`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`. Vectorized
    over dense NumPy grids with 48-hour DST anchor binary search so 35-day
    (10,080-slot) calls run in milliseconds on CPU with strict zero lookahead.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_param_keys,
    validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistorySpec, SeriesHistory,
    require_aligned_span,
)

RAMP_BLENDED_SEASONAL_MODEL_NAME = "ramp_blended_seasonal"
RAMP_BLENDED_SEASONAL_MODEL_VERSION = "1"
RAMP_BLENDED_SEASONAL_FORMAT_VERSION = "1"
RAMP_BLENDED_SEASONAL_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "max_staleness_seconds", "lookback_seconds", "slope_window_seconds", "phi",
        "tau_ramp_seconds", "tau_level_seconds", "residual_stride_seconds",
        "residual_half_life_days", "normalize_by_active_entities",
    }
)

_SLOTS_PER_DAY = 86_400 // INTERVAL_SECONDS
_TOTAL_BUCKETS = 2 * _SLOTS_PER_DAY
# 48-hour anchor spacing with binary search locates any DST transition in <=10 tz calls.
_DST_ANCHOR_SECONDS = 2 * 86_400
_MAD_SCALE = 1.4826
_VOL_FLOOR_RATIO = 0.25
_VOL_MIN_EPS = 1e-6


def _require_positive_float(value: object, name: str) -> float:
    out = require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    return out


@dataclass(frozen=True, slots=True)
class _RampParams:
    """Validated immutable hyperparameter bundle for `RampBlendedSeasonalForecaster`."""

    max_staleness_seconds: int = 3600
    lookback_seconds: int = 35 * 86_400
    slope_window_seconds: int = 1800
    phi: float = 0.85
    tau_ramp_seconds: float = 2400.0
    tau_level_seconds: float = 10_800.0
    residual_stride_seconds: int = 1800
    residual_half_life_days: float = 14.0
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        max_stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        lookback = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        slope_win = require_aligned_span(self.slope_window_seconds, "slope_window_seconds", allow_zero=False)
        require_aligned_span(self.residual_stride_seconds, "residual_stride_seconds", allow_zero=False)
        phi_val = require_finite_float(self.phi, "phi")
        if not (0.0 <= phi_val < 1.0):
            raise ValueError(f"phi must be in [0, 1), got {phi_val!r}")
        object.__setattr__(self, "phi", phi_val)
        object.__setattr__(self, "tau_ramp_seconds", _require_positive_float(self.tau_ramp_seconds, "tau_ramp_seconds"))
        object.__setattr__(self, "tau_level_seconds", _require_positive_float(self.tau_level_seconds, "tau_level_seconds"))
        object.__setattr__(self, "residual_half_life_days", _require_positive_float(self.residual_half_life_days, "residual_half_life_days"))
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        min_lookback = max(max_stale, slope_win) + INTERVAL_SECONDS
        if lookback < min_lookback:
            raise ValueError(f"lookback_seconds ({lookback}) must be >= {min_lookback}")


@dataclass(frozen=True, slots=True)
class _BucketStats:
    """Per-bucket counts, medians, and neighbor order statistics for O(1) LOO lookup."""

    counts: NDArray[np.intp]
    lo_val: NDArray[np.float64]
    hi_val: NDArray[np.float64]
    prev_val: NDArray[np.float64]
    next_val: NDArray[np.float64]
    medians: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _SeasonalProfile:
    """Filled `(day_type, tod_slot)` seasonal profile alongside raw stats for LOO residuals."""

    profile: NDArray[np.float64]
    bucket_stats: _BucketStats
    tod_stats: _BucketStats | None
    global_median: float


def _utc_offset_seconds(ts: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts + _utc_offset_seconds(ts, tz)
    tod_slot = (local_sec % 86_400) // INTERVAL_SECONDS
    # 1970-01-01 was Thursday (weekday=3); Sat/Sun map to weekday >= 5.
    day_type = 1 if ((local_sec // 86_400) + 3) % 7 >= 5 else 0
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
            offsets[pos:hi] = prev_off
            offsets[hi : nxt + 1] = nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    local_sec = start_utc + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // 86_400
    tod_slots = ((local_sec - local_day * 86_400) // INTERVAL_SECONDS).astype(np.intp)
    day_types = ((local_day + 3) % 7 >= 5).astype(np.intp)
    return day_types * _SLOTS_PER_DAY + tod_slots, tod_slots


def _extract_dense_values(history: SeriesHistory, normalize: bool) -> NDArray[np.float64]:
    n_steps = (history.as_of_utc - history.start_utc) // INTERVAL_SECONDS + 1
    pts = history.points
    if len(pts) == n_steps:
        if normalize:
            return np.fromiter((math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in pts), dtype=np.float64, count=n_steps)
        return np.fromiter((math.nan if p.load_kw is None else p.load_kw for p in pts), dtype=np.float64, count=n_steps)
    values = np.full(n_steps, np.nan, dtype=np.float64)
    start_utc = history.start_utc
    for pt in pts:
        if pt.load_kw is not None:
            values[(pt.timestamp_utc - start_utc) // INTERVAL_SECONDS] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return values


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
    if bool(np.all(bucket_stats.counts >= 2)):
        # Every weekday/weekend bucket has >=2 samples, so neither profile nor LOO needs ToD fallback.
        return _SeasonalProfile(bucket_stats.medians, bucket_stats, None, 0.0)
    global_med = float(np.nanmedian(values))
    tod_stats = _compute_bucket_stats(tod_slots, values, _SLOTS_PER_DAY)
    tod_filled = np.where(tod_stats.counts > 0, tod_stats.medians, global_med)
    profile = np.where(bucket_stats.counts > 0, bucket_stats.medians, np.concatenate((tod_filled, tod_filled)))
    return _SeasonalProfile(profile, bucket_stats, tod_stats, global_med)


def _loo_medians(stats: _BucketStats, keys: NDArray[np.intp], vals: NDArray[np.float64]) -> NDArray[np.float64]:
    cnt = stats.counts[keys]
    lo, hi = stats.lo_val[keys], stats.hi_val[keys]
    prev_v, next_v = stats.prev_val[keys], stats.next_val[keys]
    # Exact O(1) leave-one-out median removes in-window self-memorization on short cold starts.
    even_out = np.where(vals <= lo, hi, lo)
    odd_out = np.where(vals < lo, 0.5 * (lo + next_v), np.where(vals > lo, 0.5 * (prev_v + lo), 0.5 * (prev_v + next_v)))
    return np.where(cnt >= 2, np.where((cnt % 2) == 0, even_out, odd_out), np.nan)


def _compute_tod_volatility(values: NDArray[np.float64], tod_slots: NDArray[np.intp]) -> NDArray[np.float64]:
    if values.size < 2:
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    diffs = values[1:] - values[:-1]
    valid = np.isfinite(diffs)
    diff_tods = tod_slots[1:]
    k, d = (diff_tods, diffs) if bool(np.all(valid)) else (diff_tods[valid], diffs[valid])
    if d.size < 2:
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    cnts = np.bincount(k, minlength=_SLOTS_PER_DAY)
    tod_mean = np.bincount(k, weights=d, minlength=_SLOTS_PER_DAY) / np.maximum(cnts, 1)
    mad_stats = _compute_bucket_stats(k, np.abs(d - tod_mean[k]), _SLOTS_PER_DAY)
    enough = mad_stats.counts >= 3
    if bool(np.any(enough)):
        global_mad = _MAD_SCALE * float(np.median(mad_stats.medians[enough]))
    else:
        global_mad = _MAD_SCALE * float(np.median(np.abs(d - float(np.median(d)))))
    if global_mad <= _VOL_MIN_EPS:
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    tod_sigma = np.where(enough, _MAD_SCALE * mad_stats.medians, global_mad)
    return np.maximum(tod_sigma, max(_VOL_MIN_EPS, _VOL_FLOOR_RATIO * global_mad))


def _weighted_quantile(
    values: NDArray[np.float64], weights: NDArray[np.float64], target_quantile: float
) -> tuple[float, float]:
    w_sum = float(np.sum(weights))
    n_eff = (w_sum * w_sum) / float(np.sum(weights * weights))
    q_adj = min(1.0, target_quantile * (1.0 + 1.0 / n_eff))
    order = np.argsort(values, kind="mergesort")
    cum_w = np.cumsum(weights[order]) / w_sum
    idx = min(int(np.searchsorted(cum_w, q_adj, side="left")), values.size - 1)
    return float(values[order[idx]]), n_eff


def _theil_sen_slopes(
    values: NDArray[np.float64], origin_idxs: NDArray[np.intp], w_steps: int,
    diff_matrix: NDArray[np.float64], pair_i: NDArray[np.intp], pair_j: NDArray[np.intp], inv_dt: NDArray[np.float64],
) -> NDArray[np.float64]:
    if origin_idxs.size > 0 and int(origin_idxs.min()) >= w_steps:
        windows = sliding_window_view(values, w_steps + 1)[origin_idxs - w_steps]
    else:
        padded = np.concatenate((np.full(w_steps, np.nan, dtype=np.float64), values))
        windows = sliding_window_view(padded, w_steps + 1)[origin_idxs]
    all_fin = np.all(np.isfinite(windows), axis=1)
    out = np.zeros(origin_idxs.size, dtype=np.float64)
    if bool(np.any(all_fin)):
        # Complete slope windows use BLAS matmul + O(k) partition (avoids 0.0 * NaN poisoning).
        sl = (windows if bool(np.all(all_fin)) else windows[all_fin]) @ diff_matrix
        m, mid = sl.shape[1], sl.shape[1] // 2
        if m % 2 == 1:
            out[all_fin] = np.partition(sl, mid, axis=1)[:, mid]
        else:
            part = np.partition(sl, (mid - 1, mid), axis=1)
            out[all_fin] = 0.5 * (part[:, mid - 1] + part[:, mid])
    if not bool(np.all(all_fin)):
        w_part = windows[~all_fin]
        sl_part = (w_part[:, pair_j] - w_part[:, pair_i]) * inv_dt
        has = np.any(np.isfinite(sl_part), axis=1)
        if bool(np.any(has)):
            out[np.flatnonzero(~all_fin)[has]] = np.nanmedian(sl_part[has], axis=1)
    return out


class RampBlendedSeasonalForecaster(Forecaster):
    """Zero-fit forecaster blending a damped Theil-Sen ramp into a local-TZ seasonal curve."""

    def __init__(
        self, *, max_staleness_seconds: int = 3600, lookback_seconds: int = 35 * 86_400,
        slope_window_seconds: int = 1800, phi: float = 0.85, tau_ramp_seconds: float = 2400.0,
        tau_level_seconds: float = 10_800.0, residual_stride_seconds: int = 1800,
        residual_half_life_days: float = 14.0, normalize_by_active_entities: bool = True,
    ) -> None:
        self._params = _RampParams(
            max_staleness_seconds, lookback_seconds, slope_window_seconds, phi, tau_ramp_seconds,
            tau_level_seconds, residual_stride_seconds, residual_half_life_days, normalize_by_active_entities,
        )
        self._w_steps = self._params.slope_window_seconds // INTERVAL_SECONDS
        pair_i, pair_j = np.triu_indices(self._w_steps + 1, k=1)
        self._pair_i, self._pair_j = pair_i.astype(np.intp), pair_j.astype(np.intp)
        self._inv_dt = 1.0 / (pair_j - pair_i).astype(np.float64)
        self._diff_matrix = np.zeros((self._w_steps + 1, self._pair_i.size), dtype=np.float64)
        cols = np.arange(self._pair_i.size, dtype=np.intp)
        self._diff_matrix[self._pair_j, cols] = self._inv_dt
        self._diff_matrix[self._pair_i, cols] = -self._inv_dt
        self._spec = ForecasterSpec(
            name=RAMP_BLENDED_SEASONAL_MODEL_NAME, version=RAMP_BLENDED_SEASONAL_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._params.lookback_seconds),
            description="Blends damped Theil-Sen ramp into level-shifted local-TZ seasonal profile with quantile calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def params_dict(self) -> dict[str, int | float | bool]:
        """Return an immutable snapshot of validated forecaster parameters."""
        p = self._params
        return {
            "max_staleness_seconds": p.max_staleness_seconds, "lookback_seconds": p.lookback_seconds,
            "slope_window_seconds": p.slope_window_seconds, "phi": p.phi, "tau_ramp_seconds": p.tau_ramp_seconds,
            "tau_level_seconds": p.tau_level_seconds, "residual_stride_seconds": p.residual_stride_seconds,
            "residual_half_life_days": p.residual_half_life_days, "normalize_by_active_entities": p.normalize_by_active_entities,
        }

    def _point_forecast(
        self, values: NDArray[np.float64], buckets: NDArray[np.intp], profile: NDArray[np.float64],
        latest_idx: int, target_bucket: int, h_eff: int,
    ) -> tuple[float, float, float, float]:
        h_steps = h_eff // INTERVAL_SECONDS
        ramp_factor = 0.0 if self._params.phi == 0.0 else self._params.phi * (1.0 - self._params.phi**h_steps) / (1.0 - self._params.phi)
        level_decay = math.exp(-h_eff / self._params.tau_level_seconds)
        blend_w = math.exp(-h_eff / self._params.tau_ramp_seconds)
        slope = float(
            _theil_sen_slopes(
                values, np.array([latest_idx], dtype=np.intp), self._w_steps,
                self._diff_matrix, self._pair_i, self._pair_j, self._inv_dt,
            )[0]
        )
        y_latest = float(values[latest_idx])
        y_ramp = y_latest + slope * ramp_factor
        y_seas = float(profile[target_bucket]) + (y_latest - float(profile[buckets[latest_idx]])) * level_decay
        return blend_w * y_ramp + (1.0 - blend_w) * y_seas, blend_w, ramp_factor, level_decay

    def _calibrate_residuals(
        self, values: NDArray[np.float64], buckets: NDArray[np.intp], tod_slots: NDArray[np.intp],
        seasonal: _SeasonalProfile, sigma: NDArray[np.float64], h_steps: int, blend_w: float,
        ramp_factor: float, level_decay: float, target_quantile: float,
    ) -> tuple[float, int, float]:
        max_s = values.size - 1 - h_steps
        if max_s < 0:
            return 0.0, 0, 0.0
        stride = self._params.residual_stride_seconds // INTERVAL_SECONDS
        origins = np.arange(max_s % stride, max_s + 1, stride, dtype=np.intp)
        targets = origins + h_steps
        valid = np.isfinite(values[origins]) & np.isfinite(values[targets])
        origins, targets = origins[valid], targets[valid]
        if origins.size == 0:
            return 0.0, 0, 0.0
        slopes = _theil_sen_slopes(
            values, origins, self._w_steps, self._diff_matrix, self._pair_i, self._pair_j, self._inv_dt
        )
        y_orig, y_targ = values[origins], values[targets]
        s_targ = _loo_medians(seasonal.bucket_stats, buckets[targets], y_targ)
        if seasonal.tod_stats is not None:
            loo_t = _loo_medians(seasonal.tod_stats, tod_slots[targets], y_targ)
            s_targ = np.where(np.isfinite(s_targ), s_targ, np.where(np.isfinite(loo_t), loo_t, seasonal.global_median))
        y_hat = blend_w * (y_orig + slopes * ramp_factor) + (1.0 - blend_w) * (s_targ + (y_orig - seasonal.profile[buckets[origins]]) * level_decay)
        z_res = (y_targ - y_hat) / sigma[tod_slots[targets]]
        decay = -math.log(2.0) * INTERVAL_SECONDS / (self._params.residual_half_life_days * 86_400.0)
        weights = np.exp(((values.size - 1) - targets) * decay)
        z_q, n_eff = _weighted_quantile(z_res, weights, target_quantile)
        return z_q, int(z_res.size), n_eff

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._params.max_staleness_seconds:
            return None
        values = _extract_dense_values(context.target, self._params.normalize_by_active_entities)
        tz = ZoneInfo(context.timezone)
        buckets, tod_slots = _local_slots_grid(context.target.start_utc, values.size, tz)
        seasonal = _build_seasonal_profile(buckets, tod_slots, values)
        latest_idx = (latest.timestamp_utc - context.target.start_utc) // INTERVAL_SECONDS
        target_bucket, target_tod = _local_slot_for_ts(request.target_utc, tz)
        h_eff = request.target_utc - latest.timestamp_utc
        y_hat, blend_w, ramp_factor, level_decay = self._point_forecast(values, buckets, seasonal.profile, latest_idx, target_bucket, h_eff)
        sigma = _compute_tod_volatility(values, tod_slots)
        z_q, n_res, n_eff = self._calibrate_residuals(
            values, buckets, tod_slots, seasonal, sigma, h_eff // INTERVAL_SECONDS,
            blend_w, ramp_factor, level_decay, request.target_quantile,
        )
        scale = float(latest.active_entities) if self._params.normalize_by_active_entities else 1.0
        meta = (
            ("source_timestamp_utc", str(latest.timestamp_utc)), ("staleness_seconds", str(staleness)),
            ("blend_weight", f"{blend_w:.6f}"), ("calibration_residuals", str(n_res)), ("effective_samples", f"{n_eff:.2f}"),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            (y_hat + float(sigma[target_tod]) * z_q) * scale, self._spec.name, self._spec.version, meta,
        )


class RampBlendedSeasonalCodec(ForecasterCodec):
    """Versioned UTF-8 JSON codec for `RampBlendedSeasonalForecaster` (never pickle)."""

    @property
    def model_name(self) -> str:
        return RAMP_BLENDED_SEASONAL_MODEL_NAME

    @property
    def model_version(self) -> str:
        return RAMP_BLENDED_SEASONAL_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return RAMP_BLENDED_SEASONAL_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, RampBlendedSeasonalForecaster):
            raise TypeError(f"Expected RampBlendedSeasonalForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.params_dict(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> RampBlendedSeasonalForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or set(data) != RAMP_BLENDED_SEASONAL_PARAM_KEYS:
            raise ValueError(f"Invalid RampBlendedSeasonalForecaster payload: {data!r}")
        return RampBlendedSeasonalForecaster(**data)


def _build_ramp_blended_seasonal(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, RAMP_BLENDED_SEASONAL_PARAM_KEYS, RAMP_BLENDED_SEASONAL_MODEL_NAME)
    return RampBlendedSeasonalForecaster(**params)  # type: ignore[arg-type]


REGISTRATION = DirectForecasterRegistration(
    spec=RampBlendedSeasonalForecaster().spec,
    factory=_build_ramp_blended_seasonal,
    codecs=(RampBlendedSeasonalCodec(),),
)
