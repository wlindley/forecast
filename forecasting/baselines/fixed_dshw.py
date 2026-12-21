from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import json
import math
from typing import Literal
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
    shrink_gpd_shape,
    weighted_effective_sample_size,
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

FIXED_DSHW_MODEL_NAME = "fixed_dshw"
FIXED_DSHW_MODEL_VERSION = "1"
FIXED_DSHW_FORMAT_VERSION = "1"

TailMethod = Literal["pwm_gpd", "conformal"]

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_SLOTS_PER_WEEK = 7 * _SLOTS_PER_DAY
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_MAD_TO_SIGMA = 1.4826
_VOL_FLOOR_RATIO = 0.25
_VOL_MIN_EPS = 1e-6
_MIN_BUCKET_SAMPLES = 5
_MIN_TAIL_EXCEEDANCES = 15
_MIN_GPD_SHAPE = -0.25


def _require_unit_float(value: object, name: str, *, allow_zero: bool) -> float:
    val = require_finite_float(value, name)
    lo_ok = val >= 0.0 if allow_zero else val > 0.0
    if not (lo_ok and val < 1.0):
        bound = "[0, 1)" if allow_zero else "(0, 1)"
        raise ValueError(f"{name} must be in {bound}, got {val!r}")
    return val


def _require_tail_method(value: object) -> TailMethod:
    if value in ("pwm_gpd", "conformal"):
        return value
    raise ValueError(f"tail_method must be 'pwm_gpd' or 'conformal', got {value!r}")


@dataclass(frozen=True)
class FixedDshwConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    min_history_seconds: int = 14 * _SECONDS_PER_DAY
    burn_in_seconds: int = 7 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    alpha: float = 0.15
    beta: float = 0.01
    phi: float = 0.90
    delta_1: float = 0.10
    delta_2: float = 0.05
    calibration_stride_seconds: int = 1800
    weight_half_life_days: float = 14.0
    min_calibration_samples: int = 24
    normalize_by_active_entities: bool = True
    tail_method: TailMethod = "pwm_gpd"
    tail_threshold_quantile: float = 0.90
    max_gpd_shape: float = DEFAULT_GPD_XI_MAX

    def __post_init__(self) -> None:
        self._validate_spans()
        self._validate_smoothing_and_tail()

    def _validate_spans(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        min_h = require_aligned_span(self.min_history_seconds, "min_history_seconds", allow_zero=False)
        burn = require_aligned_span(self.burn_in_seconds, "burn_in_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        require_aligned_span(self.calibration_stride_seconds, "calibration_stride_seconds", allow_zero=False)
        if min_h > lb:
            raise ValueError(f"min_history_seconds ({min_h}) must be <= lookback_seconds ({lb})")
        if burn >= min_h:
            raise ValueError(f"burn_in_seconds ({burn}) must be < min_history_seconds ({min_h})")
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        require_pos_int(self.min_calibration_samples, "min_calibration_samples")

    def _validate_smoothing_and_tail(self) -> None:
        object.__setattr__(self, "alpha", _require_unit_float(self.alpha, "alpha", allow_zero=False))
        object.__setattr__(self, "beta", _require_unit_float(self.beta, "beta", allow_zero=True))
        object.__setattr__(self, "phi", _require_unit_float(self.phi, "phi", allow_zero=True))
        object.__setattr__(self, "delta_1", _require_unit_float(self.delta_1, "delta_1", allow_zero=True))
        object.__setattr__(self, "delta_2", _require_unit_float(self.delta_2, "delta_2", allow_zero=True))
        hl = require_finite_float(self.weight_half_life_days, "weight_half_life_days")
        if hl <= 0.0:
            raise ValueError(f"weight_half_life_days must be > 0, got {hl!r}")
        object.__setattr__(self, "weight_half_life_days", hl)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        _require_tail_method(self.tail_method)
        q0 = require_finite_float(self.tail_threshold_quantile, "tail_threshold_quantile")
        if not (0.5 < q0 <= 0.99):
            raise ValueError(f"tail_threshold_quantile must be in (0.5, 0.99], got {q0!r}")
        object.__setattr__(self, "tail_threshold_quantile", q0)
        max_xi = require_finite_float(self.max_gpd_shape, "max_gpd_shape")
        if not (0.0 < max_xi <= 0.5):
            raise ValueError(f"max_gpd_shape must be in (0.0, 0.5], got {max_xi!r}")
        object.__setattr__(self, "max_gpd_shape", max_xi)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FixedDshwConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid FixedDshwConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FixedDshwConfig))


@dataclass(frozen=True, slots=True)
class _DshwState:
    level: float
    trend: float
    daily: list[float]
    weekly: list[float]
    missing_run: int


@dataclass(frozen=True, slots=True)
class _FilterPlan:
    alpha: float
    phi: float
    ab: float
    d1_step: float
    d2_step: float
    phi_sum: float
    h_steps: int
    init_steps: int
    stride: int
    max_missing: int
    max_orig: int
    first_s: int


@dataclass(frozen=True, slots=True)
class _FilterResult:
    level: float
    trend: float
    daily: list[float]
    weekly: list[float]
    errs: NDArray[np.float64]
    err_tods: NDArray[np.intp]
    err_ages: NDArray[np.float64]


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_tod_tow_single(ts_utc: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts_utc + _utc_offset_seconds(ts_utc, tz)
    local_day = local_sec // _SECONDS_PER_DAY
    tod = (local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS
    return tod, ((local_day + 3) % 7) * _SLOTS_PER_DAY + tod


def _utc_offsets_grid(ts_start: int, n_steps: int, tz: ZoneInfo) -> NDArray[np.int64]:
    offsets = np.empty(n_steps, dtype=np.int64)
    anchor = _DST_ANCHOR_SECONDS // INTERVAL_SECONDS
    pos, prev_off = 0, _utc_offset_seconds(ts_start, tz)
    while pos < n_steps:
        nxt = min(pos + anchor, n_steps - 1)
        nxt_off = prev_off if nxt == pos else _utc_offset_seconds(ts_start + nxt * INTERVAL_SECONDS, tz)
        if nxt_off == prev_off:
            offsets[pos : nxt + 1] = prev_off
        else:
            lo, hi = pos, nxt
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _utc_offset_seconds(ts_start + mid * INTERVAL_SECONDS, tz) == prev_off:
                    lo = mid
                else:
                    hi = mid
            offsets[pos:hi] = prev_off
            offsets[hi : nxt + 1] = nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    return offsets


def _local_tod_tow_grid(ts_start: int, n_steps: int, tz: ZoneInfo) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    offsets = _utc_offsets_grid(ts_start, n_steps, tz)
    local_sec = ts_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    tod = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    tow = (((local_day + 3) % 7) * _SLOTS_PER_DAY + tod).astype(np.intp)
    return tod, tow


def _first_valid_timestamp(points: tuple[HistoryPoint, ...]) -> int | None:
    for pt in points:
        if pt.load_kw is not None:
            return pt.timestamp_utc
    return None


def _extract_dense_window(
    context: ForecastContext, cfg: FixedDshwConfig, normalize: bool,
) -> tuple[int, NDArray[np.float64]] | None:
    points = context.target.points
    first_valid_ts = _first_valid_timestamp(points)
    if first_valid_ts is None:
        return None
    if context.as_of_utc - first_valid_ts + INTERVAL_SECONDS < cfg.min_history_seconds:
        return None
    ts_start = max(first_valid_ts, context.as_of_utc + INTERVAL_SECONDS - cfg.lookback_seconds)
    n_steps = (context.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    if points and (points[-1].timestamp_utc - points[0].timestamp_utc) == (len(points) - 1) * INTERVAL_SECONDS:
        lo = (ts_start - points[0].timestamp_utc) // INTERVAL_SECONDS
        hi = lo + n_steps
        if 0 <= lo and hi <= len(points):
            sub = points[lo:hi]
            if normalize:
                arr = np.fromiter((math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub), dtype=np.float64, count=n_steps)
            else:
                arr = np.fromiter((math.nan if p.load_kw is None else p.load_kw for p in sub), dtype=np.float64, count=n_steps)
            return ts_start, arr
    buf = [math.nan] * n_steps
    for pt in points:
        if pt.load_kw is None or pt.timestamp_utc < ts_start:
            continue
        idx = (pt.timestamp_utc - ts_start) // INTERVAL_SECONDS
        if idx < n_steps:
            buf[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return ts_start, np.asarray(buf, dtype=np.float64)


def _initialize_dshw_state(
    values: NDArray[np.float64], tod: NDArray[np.intp], tow: NDArray[np.intp], init_steps: int,
) -> _DshwState | None:
    yi, todi, towi = values[:init_steps], tod[:init_steps], tow[:init_steps]
    valid = np.isfinite(yi)
    if not bool(valid.any()):
        return None
    yv, todv, towv = yi[valid], todi[valid], towi[valid]
    week_level = float(np.mean(yv))
    d_cnt = np.bincount(todv, minlength=_SLOTS_PER_DAY)
    d_sum = np.bincount(todv, weights=yv - week_level, minlength=_SLOTS_PER_DAY)
    d = np.where(d_cnt > 0, d_sum / np.maximum(d_cnt, 1), 0.0)
    d = d - float(np.mean(d))
    w_cnt = np.bincount(towv, minlength=_SLOTS_PER_WEEK)
    w_sum = np.bincount(towv, weights=yv - week_level - d[todv], minlength=_SLOTS_PER_WEEK)
    w_mat = np.where(w_cnt > 0, w_sum / np.maximum(w_cnt, 1), 0.0).reshape(7, _SLOTS_PER_DAY)
    w = (w_mat - np.mean(w_mat, axis=0, keepdims=True)).ravel()
    tail_n = min(_SLOTS_PER_DAY, init_steps)
    y_tail, v_tail = yi[-tail_n:], valid[-tail_n:]
    if bool(v_tail.any()):
        l0 = float(np.mean(y_tail[v_tail] - d[todi[-tail_n:][v_tail]] - w[towi[-tail_n:][v_tail]]))
    else:
        l0 = week_level
    last_valid_pos = int(np.flatnonzero(valid)[-1])
    return _DshwState(l0, 0.0, d.tolist(), w.tolist(), init_steps - 1 - last_valid_pos)


def _damped_trend_sum(phi: float, h_steps: int) -> float:
    if phi == 0.0:
        return 0.0
    return phi * (1.0 - phi**h_steps) / (1.0 - phi)


def _build_filter_plan(cfg: FixedDshwConfig, n: int, h_steps: int) -> _FilterPlan:
    burn_in = cfg.burn_in_seconds // INTERVAL_SECONDS
    init_steps = min(_SLOTS_PER_WEEK, burn_in)
    stride = cfg.calibration_stride_seconds // INTERVAL_SECONDS
    max_missing = cfg.max_staleness_seconds // INTERVAL_SECONDS
    max_orig = n - 1 - h_steps
    first_s = (burn_in + ((max_orig - burn_in) % stride)) if max_orig >= burn_in else n
    return _FilterPlan(
        cfg.alpha, cfg.phi, cfg.alpha * cfg.beta, cfg.delta_1 * (1.0 - cfg.alpha), cfg.delta_2 * (1.0 - cfg.alpha),
        _damped_trend_sum(cfg.phi, h_steps), h_steps, init_steps, stride, max_missing, max_orig, first_s,
    )


def _append_calibration_residual(
    y_list: list[float], tod_list: list[int], tow_list: list[int], tgt: int, n: int,
    l: float, b: float, d: list[float], w: list[float], phi_sum: float,
    errs: list[float], etods: list[int], eages: list[int],
) -> None:
    y_tgt = y_list[tgt]
    if y_tgt != y_tgt:
        return
    k1t = tod_list[tgt]
    errs.append(y_tgt - (l + phi_sum * b + d[k1t] + w[tow_list[tgt]]))
    etods.append(k1t)
    eages.append(n - 1 - tgt)


def _run_dshw_filter(
    y_list: list[float], tod_list: list[int], tow_list: list[int], init: _DshwState, plan: _FilterPlan,
) -> _FilterResult:
    l, b, d, w, missing_run = init.level, init.trend, init.daily, init.weekly, init.missing_run
    alpha, phi, ab, d1s, d2s, phi_sum = plan.alpha, plan.phi, plan.ab, plan.d1_step, plan.d2_step, plan.phi_sum
    n, max_orig, stride, h_steps, max_miss, next_s = len(y_list), plan.max_orig, plan.stride, plan.h_steps, plan.max_missing, plan.first_s
    errs: list[float] = []
    etods: list[int] = []
    eages: list[int] = []
    for i in range(plan.init_steps, n):
        k1, k2, yt = tod_list[i], tow_list[i], y_list[i]
        pb = phi * b
        if yt == yt:
            lp = l + pb
            e = yt - (lp + d[k1] + w[k2])
            l, b = lp + alpha * e, pb + ab * e
            d[k1] += d1s * e
            w[k2] += d2s * e
            missing_run = 0
        else:
            l, b = l + pb, pb
            missing_run += 1
        if i == next_s:
            next_s = next_s + stride if next_s + stride <= max_orig else n
            if missing_run <= max_miss:
                _append_calibration_residual(y_list, tod_list, tow_list, i + h_steps, n, l, b, d, w, phi_sum, errs, etods, eages)
    return _FilterResult(l, b, d, w, np.asarray(errs, dtype=np.float64), np.asarray(etods, dtype=np.intp), np.asarray(eages, dtype=np.float64))


def _row_medians_and_counts(mat: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    sorted_m = np.sort(mat, axis=1)
    counts = np.sum(~np.isnan(sorted_m), axis=1, dtype=np.intp)
    rows = np.arange(mat.shape[0], dtype=np.intp)
    lo = np.maximum(counts - 1, 0) // 2
    hi = np.minimum(counts // 2, mat.shape[1] - 1)
    meds = np.where(counts > 0, 0.5 * (sorted_m[rows, lo] + sorted_m[rows, hi]), np.nan)
    return meds, counts


def _compute_tod_sigma(errs: NDArray[np.float64], err_tods: NDArray[np.intp], stride_steps: int) -> NDArray[np.float64]:
    med_all = float(np.median(errs))
    sigma_global = _MAD_TO_SIGMA * float(np.median(np.abs(errs - med_all)))
    if sigma_global <= _VOL_MIN_EPS:
        return np.ones(_SLOTS_PER_DAY, dtype=np.float64)
    n_buckets = 48 if stride_steps <= 6 else 24
    width = _SLOTS_PER_DAY // n_buckets
    buckets = err_tods // width
    counts = np.bincount(buckets, minlength=n_buckets)
    max_c = int(counts.max())
    order = np.argsort(buckets, kind="mergesort")
    bs, es = buckets[order], errs[order]
    starts = np.empty(n_buckets, dtype=np.intp)
    starts[0] = 0
    np.cumsum(counts[:-1], out=starts[1:])
    grid = np.full(n_buckets * max_c, np.nan, dtype=np.float64)
    grid[bs * max_c + (np.arange(es.size, dtype=np.intp) - starts[bs])] = es
    g2 = grid.reshape(n_buckets, max_c)
    neigh = np.concatenate((np.roll(g2, 1, axis=0), g2, np.roll(g2, -1, axis=0)), axis=1)
    nmed, ncnt = _row_medians_and_counts(neigh)
    mad, _ = _row_medians_and_counts(np.abs(neigh - nmed[:, None]))
    bucket_sigma = np.where(ncnt >= _MIN_BUCKET_SAMPLES, _MAD_TO_SIGMA * mad, sigma_global)
    floor = max(_VOL_MIN_EPS, _VOL_FLOOR_RATIO * sigma_global)
    return np.repeat(np.maximum(bucket_sigma, floor), width)


def _pwm_gpd_upper_quantile(
    u_sorted: NDArray[np.float64], w_sorted: NDArray[np.float64], mid_cdf: NDArray[np.float64],
    target_quantile: float, cfg: FixedDshwConfig,
) -> float | None:
    q0 = cfg.tail_threshold_quantile
    u0 = float(np.interp(q0, mid_cdf, u_sorted))
    mask = u_sorted > u0
    z = u_sorted[mask] - u0
    if z.size < _MIN_TAIL_EXCEEDANCES:
        return None
    wz = w_sorted[mask]
    wz_sum = float(np.sum(wz))
    if wz_sum <= 0.0:
        return None
    p = (np.cumsum(wz) - 0.5 * wz) / wz_sum
    a0 = float(np.sum(wz * z)) / wz_sum
    a1 = float(np.sum(wz * (1.0 - p) * z)) / wz_sum
    denom = a0 - 2.0 * a1
    if a0 <= 1e-12 or denom <= 1e-12:
        return None
    xi = shrink_gpd_shape(2.0 - a0 / denom, int(z.size), _MIN_GPD_SHAPE, cfg.max_gpd_shape)
    sigma = a0 * (1.0 - xi)
    p_tail = (1.0 - target_quantile) / (1.0 - q0)
    if abs(xi) < 1e-6:
        return u0 - sigma * math.log(p_tail)
    return u0 + (sigma / xi) * (p_tail ** (-xi) - 1.0)


def _calibrate_residual_quantile(
    errs: NDArray[np.float64], err_tods: NDArray[np.intp], err_ages: NDArray[np.float64],
    target_quantile: float, cfg: FixedDshwConfig,
) -> tuple[NDArray[np.float64], float, float, str]:
    sigma_tod = _compute_tod_sigma(errs, err_tods, cfg.calibration_stride_seconds // INTERVAL_SECONDS)
    u = errs / sigma_tod[err_tods]
    decay = -math.log(2.0) * INTERVAL_SECONDS / (cfg.weight_half_life_days * _SECONDS_PER_DAY)
    weights = np.exp(err_ages * decay)
    w_sum = float(np.sum(weights))
    n_eff = weighted_effective_sample_size(weights)
    order = np.argsort(u, kind="mergesort")
    u_s, w_s = u[order], weights[order]
    w_norm = w_s / w_sum
    mid_cdf = np.cumsum(w_norm) - 0.5 * w_norm
    q_conf = float(np.interp(target_quantile, mid_cdf, u_s))
    if cfg.tail_method == "conformal" or target_quantile <= cfg.tail_threshold_quantile:
        return sigma_tod, q_conf, n_eff, "conformal"
    q_gpd = _pwm_gpd_upper_quantile(u_s, w_s, mid_cdf, target_quantile, cfg)
    if q_gpd is None or not math.isfinite(q_gpd):
        return sigma_tod, q_conf, n_eff, "conformal_fallback"
    return sigma_tod, q_gpd, n_eff, "pwm_gpd"


def _resolve_config(config: FixedDshwConfig | None, overrides: Mapping[str, object]) -> FixedDshwConfig:
    if config is not None and not isinstance(config, FixedDshwConfig):
        raise TypeError(f"config must be FixedDshwConfig, got {type(config).__name__}")
    base = config if config is not None else FixedDshwConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown FixedDshwConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return FixedDshwConfig.from_dict(merged)


class FixedDshwForecaster(Forecaster):

    def __init__(self, config: FixedDshwConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._spec = ForecasterSpec(
            name=FIXED_DSHW_MODEL_NAME,
            version=FIXED_DSHW_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-fit additive damped-trend Double-Seasonal Holt-Winters with ToD MAD tail calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FixedDshwConfig:
        return self._config

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, filt: _FilterResult,
        sigma_tod: NDArray[np.float64], q_u: float, n_eff: float, tail_used: str,
        tz: ZoneInfo, h_eff: int, scale: float, staleness: int,
    ) -> Forecast:
        tgt_tod, tgt_tow = _local_tod_tow_single(request.target_utc, tz)
        y_point = filt.level + _damped_trend_sum(self._config.phi, h_eff) * filt.trend + filt.daily[tgt_tod] + filt.weekly[tgt_tow]
        margin_norm = q_u * float(sigma_tod[tgt_tod])
        predicted_kw = (y_point + margin_norm) * scale
        metadata = (
            ("tail_method", tail_used),
            ("tail_margin_kw", f"{margin_norm * scale:.6f}"),
            ("calibration_samples", str(int(filt.errs.size))),
            ("n_eff", f"{n_eff:.2f}"),
            ("staleness_seconds", str(staleness)),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=metadata,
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
        extracted = _extract_dense_window(context, self._config, use_norm)
        if extracted is None:
            return None
        ts_start, values = extracted
        tz = ZoneInfo(context.timezone)
        tod, tow = _local_tod_tow_grid(ts_start, values.size, tz)
        h_eff = (request.target_utc - context.as_of_utc) // INTERVAL_SECONDS
        plan = _build_filter_plan(self._config, values.size, h_eff)
        init = _initialize_dshw_state(values, tod, tow, plan.init_steps)
        if init is None:
            return None
        filt = _run_dshw_filter(values.tolist(), tod.tolist(), tow.tolist(), init, plan)
        if filt.errs.size < self._config.min_calibration_samples:
            return None
        sigma_tod, q_u, n_eff, tail_used = _calibrate_residual_quantile(
            filt.errs, filt.err_tods, filt.err_ages, request.target_quantile, self._config,
        )
        scale = float(latest.active_entities) if use_norm else 1.0
        return self._build_forecast(context, request, filt, sigma_tod, q_u, n_eff, tail_used, tz, h_eff, scale, staleness)


class FixedDshwCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FIXED_DSHW_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FIXED_DSHW_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FIXED_DSHW_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FixedDshwForecaster):
            raise TypeError(f"Expected FixedDshwForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": FIXED_DSHW_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FixedDshwForecaster:
        if manifest.format_version != FIXED_DSHW_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != FIXED_DSHW_FORMAT_VERSION:
            raise ValueError(f"Invalid FixedDshwForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid FixedDshwConfig payload: {raw_cfg!r}")
        return FixedDshwForecaster(config=FixedDshwConfig.from_dict(raw_cfg))


def _build_fixed_dshw(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return FixedDshwForecaster()
    return FixedDshwForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=FixedDshwForecaster().spec,
    factory=_build_fixed_dshw,
    codecs=(FixedDshwCodec(),),
)
