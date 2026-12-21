from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_can_predict_args,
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

DIURNAL_RATIO_MODEL_NAME = "diurnal_ratio"
DIURNAL_RATIO_MODEL_VERSION = "1"
DIURNAL_RATIO_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MIN_DAYTYPE_SAMPLES = 3
_MAD_TO_SIGMA = 1.4826
_SIGMA_FLOOR = 1e-6
_EPS_FLOOR = 1e-6
_EPS_SCALE_FRAC = 0.05
_GET_TS = attrgetter("timestamp_utc")
_GET_LOAD = attrgetter("load_kw")
_GET_ENTITIES = attrgetter("active_entities")
_SLOT_ROWS = np.arange(_SLOTS_PER_DAY, dtype=np.int32)


@dataclass(frozen=True)
class DiurnalRatioConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    normalize_by_active_entities: bool = True
    ratio_window_seconds: int = 3600
    damping_half_life_seconds: int = 10800
    min_ratio: float = 0.25
    max_ratio: float = 4.0
    calibration_window_seconds: int = 28 * _SECONDS_PER_DAY
    calibration_stride_seconds: int = 1800
    weight_half_life_seconds: int = 14 * _SECONDS_PER_DAY
    min_calibration_samples: int = 24

    def __post_init__(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        win = require_aligned_span(self.ratio_window_seconds, "ratio_window_seconds", allow_zero=False)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        if stale > lb or win > lb:
            raise ValueError("max_staleness_seconds and ratio_window_seconds must be <= lookback_seconds")
        require_pos_int(self.damping_half_life_seconds, "damping_half_life_seconds")
        min_r = require_finite_float(self.min_ratio, "min_ratio")
        max_r = require_finite_float(self.max_ratio, "max_ratio")
        if not (0.0 < min_r <= 1.0 <= max_r):
            raise ValueError(f"Expected 0 < min_ratio <= 1.0 <= max_ratio, got [{min_r}, {max_r}]")
        object.__setattr__(self, "min_ratio", min_r)
        object.__setattr__(self, "max_ratio", max_r)
        require_aligned_span(self.calibration_window_seconds, "calibration_window_seconds", allow_zero=False)
        require_aligned_span(self.calibration_stride_seconds, "calibration_stride_seconds", allow_zero=False)
        require_pos_int(self.weight_half_life_seconds, "weight_half_life_seconds")
        require_pos_int(self.min_calibration_samples, "min_calibration_samples")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> DiurnalRatioConfig:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid DiurnalRatioConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class CausalPointResiduals:
    point_forecast: float
    target_timestamps_utc: NDArray[np.int64]
    residuals: NDArray[np.float64]
    scale: float


@dataclass(frozen=True, slots=True)
class _HistoryArrays:
    ts_start: int
    dense_z: NDArray[np.float64]
    dense_local_day: NDArray[np.int64]
    dense_day_type: NDArray[np.int8]
    dense_tod_slot: NDArray[np.int16]
    last_valid_idx: NDArray[np.int32]
    day_origin: int
    day_grid: NDArray[np.float64]
    day_is_weekend: NDArray[np.bool_]
    grid_has_nan: bool
    scale: float
    eps: float


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def _project_local_time(
    ts_utc: NDArray[np.int64], tz: ZoneInfo
) -> tuple[NDArray[np.int64], NDArray[np.int8], NDArray[np.int16]]:
    if ts_utc.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int16)
    utc_days = ts_utc // _SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    bound_offs = [_utc_offset_seconds(d * _SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array([_utc_offset_seconds(int(t), tz) for t in ts_utc[mask]], dtype=np.int64)
    local_sec = ts_utc + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    day_type = (((local_day + 3) % 7) >= 5).astype(np.int8)
    tod_slot = ((local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.int16)
    return local_day, day_type, tod_slot


def _row_median_and_count(
    mat: NDArray[np.float64], *, check_nan: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    n_rows, n_cols = mat.shape
    if n_cols == 0:
        return np.full(n_rows, np.nan, dtype=np.float64), np.zeros(n_rows, dtype=np.int32)
    sorted_m = np.sort(mat, axis=1)
    if not check_nan or not np.isnan(sorted_m[:, -1]).any():
        lo, hi = (n_cols - 1) // 2, n_cols // 2
        med = sorted_m[:, lo] if lo == hi else 0.5 * (sorted_m[:, lo] + sorted_m[:, hi])
        return med, np.full(n_rows, n_cols, dtype=np.int32)
    counts = np.sum(~np.isnan(sorted_m), axis=1, dtype=np.int32)
    rows = _SLOT_ROWS if n_rows == _SLOTS_PER_DAY else np.arange(n_rows, dtype=np.int32)
    lo_a, hi_a = np.maximum(counts - 1, 0) // 2, counts // 2
    return np.where(counts > 0, 0.5 * (sorted_m[rows, lo_a] + sorted_m[rows, hi_a]), np.nan), counts


def _build_day_grid(
    local_day: NDArray[np.int64], tod_slot: NDArray[np.int16], z: NDArray[np.float64]
) -> tuple[int, NDArray[np.float64], NDArray[np.bool_], bool]:
    day_origin = int(local_day.min())
    n_days = int(local_day.max()) - day_origin + 1
    flat = tod_slot.astype(np.int64) * n_days + (local_day - day_origin)
    counts = np.bincount(flat, minlength=_SLOTS_PER_DAY * n_days).reshape(_SLOTS_PER_DAY, n_days)
    sums = np.bincount(flat, weights=z, minlength=_SLOTS_PER_DAY * n_days).reshape(_SLOTS_PER_DAY, n_days)
    has_nan = bool((counts == 0).any())
    grid = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan) if has_nan else sums / counts
    is_weekend = (((np.arange(day_origin, day_origin + n_days) + 3) % 7) >= 5)
    return day_origin, grid, is_weekend, has_nan


def _write_profile_slice(
    out: NDArray[np.float64],
    w0_m: NDArray[np.float64], w0_c: NDArray[np.int32],
    w1_m: NDArray[np.float64], w1_c: NDArray[np.int32],
    grid_prefix: NDArray[np.float64], has_nan: bool,
) -> bool:
    if not ((w0_c < _MIN_DAYTYPE_SAMPLES).any() or (w1_c < _MIN_DAYTYPE_SAMPLES).any()):
        out[0], out[1] = w0_m, w1_m
        return True
    pooled, _ = _row_median_and_count(grid_prefix, check_nan=has_nan)
    if has_nan and np.isnan(pooled).any():
        valid = grid_prefix[~np.isnan(grid_prefix)]
        if valid.size == 0:
            return False
        pooled = np.where(np.isnan(pooled), float(np.median(valid)), pooled)
    out[0] = np.where(w0_c >= _MIN_DAYTYPE_SAMPLES, w0_m, pooled)
    out[1] = np.where(w1_c >= _MIN_DAYTYPE_SAMPLES, w1_m, pooled)
    return True


def _build_causal_profiles(
    grid: NDArray[np.float64], is_weekend: NDArray[np.bool_], needed_days: set[int], has_nan: bool
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    n_days = grid.shape[1]
    wkday_mat = np.ascontiguousarray(grid[:, ~is_weekend])
    wkend_mat = np.ascontiguousarray(grid[:, is_weekend])
    stack = np.full((n_days + 1, 2, _SLOTS_PER_DAY), np.nan, dtype=np.float64)
    has_prof = np.zeros(n_days + 1, dtype=np.bool_)
    w0_m, w0_c = np.full(_SLOTS_PER_DAY, np.nan), np.zeros(_SLOTS_PER_DAY, dtype=np.int32)
    w1_m, w1_c = np.full(_SLOTS_PER_DAY, np.nan), np.zeros(_SLOTS_PER_DAY, dtype=np.int32)
    nw0 = nw1 = computed_w0 = computed_w1 = 0
    for k in range(1, n_days + 1):
        if is_weekend[k - 1]:
            nw1 += 1
        else:
            nw0 += 1
        if k not in needed_days and k != n_days:
            continue
        if nw0 != computed_w0:
            w0_m, w0_c = _row_median_and_count(wkday_mat[:, :nw0], check_nan=has_nan)
            computed_w0 = nw0
        if nw1 != computed_w1:
            w1_m, w1_c = _row_median_and_count(wkend_mat[:, :nw1], check_nan=has_nan)
            computed_w1 = nw1
        has_prof[k] = _write_profile_slice(stack[k], w0_m, w0_c, w1_m, w1_c, grid[:, :k], has_nan)
    return stack, has_prof


def _compute_sigma_tod(
    grid: NDArray[np.float64], is_weekend: NDArray[np.bool_], full_profile: NDArray[np.float64], has_nan: bool
) -> NDArray[np.float64]:
    dev = grid - full_profile[is_weekend.astype(np.int8)].T
    neigh = np.concatenate((np.roll(dev, 1, axis=0), dev, np.roll(dev, -1, axis=0)), axis=1)
    neigh_med, neigh_cnt = _row_median_and_count(neigh, check_nan=has_nan)
    mad, _ = _row_median_and_count(np.abs(neigh - neigh_med[:, None]), check_nan=has_nan)
    sigma_raw = _MAD_TO_SIGMA * mad
    good = (neigh_cnt >= _MIN_DAYTYPE_SAMPLES) & np.isfinite(sigma_raw)
    if good.any():
        sigma_global = float(np.median(sigma_raw[good]))
    else:
        valid = dev[~np.isnan(dev)]
        sigma_global = _MAD_TO_SIGMA * float(np.median(np.abs(valid - float(np.median(valid))))) if valid.size else 0.0
    floor = max(0.25 * sigma_global, _SIGMA_FLOOR)
    return np.where(good, np.maximum(sigma_raw, floor), max(sigma_global, _SIGMA_FLOOR))


def _build_history_arrays(
    context: ForecastContext, latest: HistoryPoint, normalize: bool, tz: ZoneInfo
) -> _HistoryArrays | None:
    valid = [p for p in context.target.points if p.load_kw is not None]
    if not valid:
        return None
    n_valid = len(valid)
    ts_arr = np.fromiter(map(_GET_TS, valid), dtype=np.int64, count=n_valid)
    z_arr = np.fromiter(map(_GET_LOAD, valid), dtype=np.float64, count=n_valid)
    if normalize:
        z_arr = z_arr / np.fromiter(map(_GET_ENTITIES, valid), dtype=np.float64, count=n_valid)
        scale = float(latest.active_entities)
    else:
        scale = 1.0
    ts_start = int(ts_arr[0])
    n_steps = (context.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    dense_ts = ts_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
    dense_day, dense_dt, dense_slot = _project_local_time(dense_ts, tz)
    dense_z = np.full(n_steps, np.nan, dtype=np.float64)
    vidx = ((ts_arr - ts_start) // INTERVAL_SECONDS).astype(np.int32)
    dense_z[vidx] = z_arr
    last_valid = np.maximum.accumulate(np.where(~np.isnan(dense_z), np.arange(n_steps, dtype=np.int32), -1))
    day_origin, day_grid, day_wkend, grid_has_nan = _build_day_grid(dense_day[vidx], dense_slot[vidx], z_arr)
    eps = max(_EPS_FLOOR, _EPS_SCALE_FRAC * float(np.median(np.abs(z_arr[:: max(1, n_valid // 512)]))))
    return _HistoryArrays(
        ts_start, dense_z, dense_day, dense_dt, dense_slot, last_valid, day_origin, day_grid, day_wkend, grid_has_nan,
        scale, eps,
    )


def _eval_batch_points(
    hist: _HistoryArrays,
    prof_stack: NDArray[np.float64],
    day_indices: NDArray[np.int32],
    win_ends: NDArray[np.int32],
    target_dt: NDArray[np.int8],
    target_slot: NDArray[np.int16],
    cfg: DiurnalRatioConfig,
    gamma: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    win_steps = cfg.ratio_window_seconds // INTERVAL_SECONDS
    win_idx = win_ends[:, None] - np.arange(win_steps - 1, -1, -1, dtype=np.int32)[None, :]
    in_bounds = (win_idx >= 0) & (win_idx < hist.dense_z.size)
    safe_idx = np.clip(win_idx, 0, hist.dense_z.size - 1)
    z_win = np.where(in_bounds, hist.dense_z[safe_idx], np.nan)
    s_win = np.where(
        in_bounds & ~np.isnan(z_win),
        prof_stack[day_indices[:, None], hist.dense_day_type[safe_idx], hist.dense_tod_slot[safe_idx]],
        np.nan,
    )
    y_recent, _ = _row_median_and_count(z_win)
    s_recent, _ = _row_median_and_count(s_win)
    s_target = prof_stack[day_indices, target_dt, target_slot]
    use_mult = (s_recent > hist.eps) & (s_target > hist.eps) & (y_recent > 0.0)
    safe_s = np.where(use_mult, s_recent, 1.0)
    safe_y = np.where(use_mult, y_recent, 1.0)
    factor = np.power(np.clip(safe_y / safe_s, cfg.min_ratio, cfg.max_ratio), gamma)
    shift = (y_recent - s_recent) * gamma
    return np.where(use_mult, s_target * factor, s_target + shift), use_mult, np.where(use_mult, factor, shift)


def _select_calibration_origins(
    hist: _HistoryArrays, cfg: DiurnalRatioConfig, h_steps: int, window_seconds: int, stride_seconds: int
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    stride_steps = stride_seconds // INTERVAL_SECONDS
    max_origins = window_seconds // stride_seconds
    s_max = (hist.dense_z.size - 1) - h_steps
    if s_max < 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    count = min(max_origins, s_max // stride_steps + 1)
    s_idx = s_max - np.arange(count, dtype=np.int32) * stride_steps
    lv = hist.last_valid_idx[s_idx]
    day_k = (hist.dense_local_day[s_idx] - hist.day_origin).astype(np.int32)
    keep = (
        (~np.isnan(hist.dense_z[s_idx + h_steps]))
        & (lv >= 0)
        & ((s_idx - lv) * INTERVAL_SECONDS <= cfg.max_staleness_seconds)
        & (day_k >= 1)
    )
    s_idx, lv, day_k = s_idx[keep], lv[keep], day_k[keep]
    win_steps = cfg.ratio_window_seconds // INTERVAL_SECONDS
    win_ends = np.where((s_idx - lv) < win_steps, s_idx, lv).astype(np.int32)
    return s_idx, win_ends, day_k


def _eval_origin_point(
    hist: _HistoryArrays, prof_stack: NDArray[np.float64], request: ForecastRequest,
    tz: ZoneInfo, cfg: DiurnalRatioConfig, gamma: float, staleness: int,
) -> tuple[float, bool, float, int]:
    _, tgt_dt, tgt_slot = _project_local_time(np.array([request.target_utc], dtype=np.int64), tz)
    win_steps = cfg.ratio_window_seconds // INTERVAL_SECONDS
    origin_idx = (request.origin_utc - hist.ts_start) // INTERVAL_SECONDS
    latest_idx = (request.origin_utc - staleness - hist.ts_start) // INTERVAL_SECONDS
    win_end = origin_idx if (origin_idx - latest_idx) < win_steps else latest_idx
    full_day = np.array([hist.day_grid.shape[1]], dtype=np.int32)
    z_pts, is_mult, reg_vals = _eval_batch_points(
        hist, prof_stack, full_day, np.array([win_end], dtype=np.int32), tgt_dt, tgt_slot, cfg, gamma
    )
    return float(z_pts[0]), bool(is_mult[0]), float(reg_vals[0]), int(tgt_slot[0])


def _weighted_conformal_quantile(
    u: NDArray[np.float64], age_seconds: NDArray[np.float64], target_quantile: float, weight_half_life_seconds: int
) -> tuple[float, float]:
    weights = np.exp(-math.log(2.0) * (age_seconds / float(weight_half_life_seconds)))
    return weighted_linear_quantile(u, weights, target_quantile), weighted_effective_sample_size(weights)


def _calibrate_conformal(
    hist: _HistoryArrays, cfg: DiurnalRatioConfig, request: ForecastRequest, gamma: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, int, float] | None:
    h_steps = request.horizon_seconds // INTERVAL_SECONDS
    s_idx, win_ends, day_k = _select_calibration_origins(
        hist, cfg, h_steps, cfg.calibration_window_seconds, cfg.calibration_stride_seconds
    )
    if s_idx.size < cfg.min_calibration_samples:
        return None
    prof_stack, has_prof = _build_causal_profiles(
        hist.day_grid, hist.day_is_weekend, set(day_k.tolist()), hist.grid_has_nan
    )
    n_days = hist.day_grid.shape[1]
    if not has_prof[n_days]:
        return None
    ok = has_prof[day_k]
    if int(np.sum(ok)) < cfg.min_calibration_samples:
        return None
    sigma_tod = _compute_sigma_tod(hist.day_grid, hist.day_is_weekend, prof_stack[n_days], hist.grid_has_nan)
    t_idx = s_idx[ok] + h_steps
    z_hat, _, _ = _eval_batch_points(
        hist, prof_stack, day_k[ok], win_ends[ok], hist.dense_day_type[t_idx], hist.dense_tod_slot[t_idx], cfg, gamma
    )
    u_cal = (hist.dense_z[t_idx] - z_hat) / sigma_tod[hist.dense_tod_slot[t_idx]]
    age_cal = ((hist.dense_z.size - 1) - t_idx).astype(np.float64) * INTERVAL_SECONDS
    q_u, n_eff = _weighted_conformal_quantile(u_cal, age_cal, request.target_quantile, cfg.weight_half_life_seconds)
    return prof_stack, sigma_tod, q_u, u_cal.size, n_eff


def _resolve_config(config: DiurnalRatioConfig | None, overrides: Mapping[str, object]) -> DiurnalRatioConfig:
    if config is not None and not isinstance(config, DiurnalRatioConfig):
        raise TypeError(f"config must be DiurnalRatioConfig, got {type(config).__name__}")
    base = config if config is not None else DiurnalRatioConfig()
    if not overrides:
        return base
    unknown = set(overrides) - {f.name for f in fields(DiurnalRatioConfig)}
    if unknown:
        raise ValueError(f"Unknown DiurnalRatioConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return DiurnalRatioConfig.from_dict(merged)


class DiurnalRatioForecaster(Forecaster):

    def __init__(self, config: DiurnalRatioConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._spec = ForecasterSpec(
            name=DIURNAL_RATIO_MODEL_NAME,
            version=DIURNAL_RATIO_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Scales local weekday/weekend diurnal profile by current load ratio with conformal margin.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> DiurnalRatioConfig:
        return self._config

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        horizon, available = validate_can_predict_args(
            horizon_seconds, available_history_seconds=available_history_seconds
        )
        effective_lb = (
            self._config.lookback_seconds if available is None else min(self._config.lookback_seconds, available)
        )
        min_cal_span = max(
            7 * _SECONDS_PER_DAY,
            _SECONDS_PER_DAY + (self._config.min_calibration_samples - 1) * self._config.calibration_stride_seconds,
        )
        remaining = effective_lb - horizon
        if remaining < min_cal_span:
            return (
                False,
                f"lookback ({effective_lb}s) minus horizon ({horizon}s) leaves {remaining}s (< {min_cal_span}s)",
            )
        return (True, None)

    def _prepare_history(
        self, context: ForecastContext, request: ForecastRequest
    ) -> tuple[_HistoryArrays, ZoneInfo, float, int] | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        tz = ZoneInfo(context.timezone)
        use_norm = effective_normalize_by_active_entities(self._config.normalize_by_active_entities, context)
        hist = _build_history_arrays(context, latest, use_norm, tz)
        if hist is None:
            return None
        gamma = 0.5 ** (request.horizon_seconds / float(self._config.damping_half_life_seconds))
        return hist, tz, gamma, staleness

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, hist: _HistoryArrays, prof_stack: NDArray[np.float64],
        sigma_tod: NDArray[np.float64], tz: ZoneInfo, gamma: float, q_u: float, n_cal: int, n_eff: float, staleness: int,
    ) -> Forecast:
        z_pt, is_mult, reg_val, slot_i = _eval_origin_point(hist, prof_stack, request, tz, self._config, gamma, staleness)
        margin_z = q_u * float(sigma_tod[slot_i])
        predicted_kw = (z_pt + margin_z) * hist.scale
        mode = "multiplicative" if is_mult else "additive"
        reg_key = "regime_factor" if mode == "multiplicative" else "regime_shift"
        metadata = (
            ("mode", mode), (reg_key, f"{reg_val:.6f}"), ("conformal_margin_kw", f"{margin_z * hist.scale:.6f}"),
            ("calibration_samples", str(n_cal)), ("n_eff", f"{n_eff:.2f}"), ("staleness_seconds", str(staleness)),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=metadata,
        )

    def evaluate_causal_point_residuals(
        self, context: ForecastContext, request: ForecastRequest, lookback_seconds: int, stride_seconds: int
    ) -> CausalPointResiduals | None:
        prepared = self._prepare_history(context, request)
        if prepared is None:
            return None
        hist, tz, gamma, staleness = prepared
        h_steps = request.horizon_seconds // INTERVAL_SECONDS
        s_idx, win_ends, day_k = _select_calibration_origins(hist, self._config, h_steps, lookback_seconds, stride_seconds)
        prof_stack, has_prof = _build_causal_profiles(
            hist.day_grid, hist.day_is_weekend, set(day_k.tolist()), hist.grid_has_nan
        )
        if not has_prof[hist.day_grid.shape[1]]:
            return None
        z_pt, _, _, _ = _eval_origin_point(hist, prof_stack, request, tz, self._config, gamma, staleness)
        if not math.isfinite(z_pt):
            return None
        ok = has_prof[day_k]
        if not bool(np.any(ok)):
            return CausalPointResiduals(z_pt, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), hist.scale)
        s_ok, w_ok, d_ok = s_idx[ok][::-1], win_ends[ok][::-1], day_k[ok][::-1]
        t_idx = s_ok + h_steps
        z_hat, _, _ = _eval_batch_points(
            hist, prof_stack, d_ok, w_ok, hist.dense_day_type[t_idx], hist.dense_tod_slot[t_idx], self._config, gamma
        )
        target_ts = hist.ts_start + t_idx.astype(np.int64) * INTERVAL_SECONDS
        return CausalPointResiduals(z_pt, target_ts, hist.dense_z[t_idx] - z_hat, hist.scale)

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        prepared = self._prepare_history(context, request)
        if prepared is None:
            return None
        hist, tz, gamma, staleness = prepared
        cal = _calibrate_conformal(hist, self._config, request, gamma)
        if cal is None:
            return None
        prof_stack, sigma_tod, q_u, n_cal, n_eff = cal
        return self._build_forecast(context, request, hist, prof_stack, sigma_tod, tz, gamma, q_u, n_cal, n_eff, staleness)


class DiurnalRatioCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return DIURNAL_RATIO_MODEL_NAME

    @property
    def model_version(self) -> str:
        return DIURNAL_RATIO_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return DIURNAL_RATIO_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, DiurnalRatioForecaster):
            raise TypeError(f"Expected DiurnalRatioForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.config.to_dict(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> DiurnalRatioForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid DiurnalRatioForecaster payload: {data!r}")
        return DiurnalRatioForecaster(config=DiurnalRatioConfig.from_dict(data))


def _build_diurnal_ratio(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return DiurnalRatioForecaster()
    return DiurnalRatioForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=DiurnalRatioForecaster().spec,
    factory=_build_diurnal_ratio,
    codecs=(DiurnalRatioCodec(),),
)
