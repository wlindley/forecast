from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from functools import lru_cache
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    Forecaster,
    ForecasterCodec,
    TrainableForecaster,
    TrainableForecasterRegistration,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines._tail_math import compute_smoothed_tod_sigma
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    decode_v1_json,
    decode_versioned_json,
    deserialize_series_tails,
    encode_versioned_json,
    fit_family_conformal_tails,
    predict_tail_quantile,
    select_series_tail,
    serialize_series_tails,
)
from forecasting.trainable._series import (
    SLOTS_PER_DAY,
    build_diurnal_profile,
    compute_series_robust_scale,
    extract_series_grid,
    local_bucket_for_ts,
    local_time_features,
)

FITTED_KALMAN_MODEL_NAME = "fitted_kalman_seasonal"
FITTED_KALMAN_MODEL_VERSION = "2"
FITTED_KALMAN_FORMAT_VERSION = "2"
_FITTED_KALMAN_V1_VERSION = "1"
_SECONDS_PER_DAY = 86_400
_SIGMA_EPS = 1e-6


@dataclass(frozen=True)
class FittedKalmanConfig:

    train_lookback_seconds: int = 60 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 14_400
    innovation_stride_seconds: int = 3_600
    burn_in_seconds: int = 3_600
    min_train_samples: int = 24
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        require_aligned_span(self.innovation_stride_seconds, "innovation_stride_seconds", allow_zero=False)
        require_aligned_span(self.burn_in_seconds, "burn_in_seconds", allow_zero=True)
        require_pos_int(self.min_train_samples, "min_train_samples")
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FittedKalmanConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid FittedKalmanConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


@lru_cache(maxsize=256)
def _kalman_horizon_factors(phi: float, level_snr: float, slope_snr: float, h_steps: int) -> tuple[float, float]:
    a_h = (phi * (1.0 - phi**h_steps) / (1.0 - phi)) if abs(1.0 - phi) > 1e-6 else float(h_steps)
    p00, p01, p11, phi2 = 0.0, 0.0, 0.0, phi * phi
    for _ in range(min(h_steps, 4096)):
        p00 = p00 + 2.0 * phi * p01 + phi2 * p11 + level_snr
        p01 = phi * (p01 + phi * p11)
        p11 = phi2 * p11 + slope_snr
    if h_steps > 4096:
        p00 += float(h_steps - 4096) * (level_snr + slope_snr / max(1.0 - phi2, 1e-4))
    return a_h, max(p00, 1e-6)


_STEADY_TOL = 1e-11
_MIN_LFILTER_RUN = 8


def _kalman_scalar_step(
    val: float, l_cur: float, b_cur: float, c00: float, c01: float, c11: float,
    phi: float, phi2: float, level_snr: float, slope_snr: float,
) -> tuple[float, float, float, float, float, bool]:
    l_p, b_p = l_cur + phi * b_cur, phi * b_cur
    q00 = c00 + 2.0 * phi * c01 + phi2 * c11 + level_snr
    q01, q11 = phi * (c01 + phi * c11), phi2 * c11 + slope_snr
    if not math.isfinite(val):
        return l_p, b_p, q00, q01, q11, False
    inv_s, inn = 1.0 / (q00 + 1.0), val - l_p
    nc00, nc01, nc11 = q00 * inv_s, q01 * inv_s, max(0.0, q11 - (q01 * q01) * inv_s)
    converged = max(abs(nc00 - c00), abs(nc01 - c01), abs(nc11 - c11)) < _STEADY_TOL
    return l_p + nc00 * inn, b_p + nc01 * inn, nc00, nc01, nc11, converged


def _kalman_lfilter_run(
    seg: NDArray[np.float64], l_cur: float, b_cur: float, k0: float, k1: float, phi: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    m = 1.0 - k0
    a1 = -(m + phi * (1.0 - k1))
    a2 = m * phi
    a = np.array([1.0, a1, a2], dtype=np.float64)
    b_l = np.array([k0, phi * (k1 - k0), 0.0], dtype=np.float64)
    zi_l = np.array([m * l_cur + m * phi * b_cur, -a2 * l_cur], dtype=np.float64)
    b_b = np.array([k1, -k1, 0.0], dtype=np.float64)
    zi_b = np.array([-k1 * l_cur + phi * (1.0 - k1) * b_cur, -a2 * b_cur], dtype=np.float64)
    lvl_seg, _ = lfilter(b_l, a, seg, zi=zi_l)
    slp_seg, _ = lfilter(b_b, a, seg, zi=zi_b)
    return np.asarray(lvl_seg, dtype=np.float64), np.asarray(slp_seg, dtype=np.float64)


def _next_nonfinite_indices(residuals: NDArray[np.float64]) -> NDArray[np.intp]:
    nan_pos = np.flatnonzero(~np.isfinite(residuals))
    sentinel = np.array([residuals.size], dtype=np.intp)
    return sentinel if nan_pos.size == 0 else np.concatenate((nan_pos, sentinel))


def _filter_kalman(
    residuals: NDArray[np.float64], phi: float, level_snr: float, slope_snr: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n, phi2 = residuals.size, phi * phi
    lvl, slp, p00, p01 = np.zeros(n), np.zeros(n), np.ones(n), np.zeros(n)
    p11 = np.full(n, slope_snr / max(1.0 - phi2, 1e-4), dtype=np.float64)
    if n == 0:
        return lvl, slp, p00, p01, p11
    l_cur, b_cur, c00, c01, c11, started = 0.0, 0.0, 1.0, 0.0, float(p11[0]), False
    nan_stops, stop_ptr, i = _next_nonfinite_indices(residuals), 0, 0
    while i < n:
        val = float(residuals[i])
        if not started:
            if math.isfinite(val):
                l_cur, started = val, True
            lvl[i], slp[i], p00[i], p01[i], p11[i], i = l_cur, b_cur, c00, c01, c11, i + 1
            continue
        l_cur, b_cur, c00, c01, c11, converged = _kalman_scalar_step(
            val, l_cur, b_cur, c00, c01, c11, phi, phi2, level_snr, slope_snr
        )
        lvl[i], slp[i], p00[i], p01[i], p11[i], i = l_cur, b_cur, c00, c01, c11, i + 1
        if converged and i < n:
            while int(nan_stops[stop_ptr]) < i:
                stop_ptr += 1
            run_end = int(nan_stops[stop_ptr])
            if run_end - i >= _MIN_LFILTER_RUN:
                lvl[i:run_end], slp[i:run_end] = _kalman_lfilter_run(residuals[i:run_end], l_cur, b_cur, c00, c01, phi)
                p00[i:run_end], p01[i:run_end], p11[i:run_end] = c00, c01, c11
                l_cur, b_cur, i = float(lvl[run_end - 1]), float(slp[run_end - 1]), run_end
    return lvl, slp, p00, p01, p11


def _collect_tod_innovations(
    residuals: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    tod_slots: NDArray[np.intp],
    phi: float,
    level_snr: float,
    slope_snr: float,
    h_steps: int,
    burn_steps: int,
    stride_steps: int,
    filtered: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    if residuals.size <= burn_steps + h_steps:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64), np.ones(SLOTS_PER_DAY, dtype=np.float64)
    lvl, slp, p00, p01, p11 = _filter_kalman(residuals, phi, level_snr, slope_snr) if filtered is None else filtered
    a_h, c_h = _kalman_horizon_factors(phi, level_snr, slope_snr, h_steps)
    idx = np.arange(burn_steps, residuals.size - h_steps, stride_steps, dtype=np.intp)
    fut, pred = residuals[idx + h_steps], lvl[idx] + a_h * slp[idx]
    p_norm = np.maximum(p00[idx] + 2.0 * a_h * p01[idx] + (a_h * a_h) * p11[idx] + c_h, 1.0)
    mask = np.isfinite(fut) & np.isfinite(pred)
    raw_err = (fut[mask] - pred[mask]) / np.sqrt(p_norm[mask])
    tgt_idx = idx[mask] + h_steps
    tgt_tod = tod_slots[tgt_idx]
    sigma_tod, sigma_g = compute_smoothed_tod_sigma(raw_err, tgt_tod, stride_steps=stride_steps)
    denom = np.maximum(sigma_tod[tgt_tod] if sigma_g > _SIGMA_EPS else np.ones_like(raw_err), _SIGMA_EPS)
    return raw_err / denom, timestamps_utc[tgt_idx], sigma_tod


def _prepare_training_residuals(
    contexts: Sequence[ForecastContext], config: FittedKalmanConfig
) -> list[tuple[str, NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]]:
    prepared: list[tuple[str, NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]] = []
    for ctx in contexts:
        grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
        if grid.values.size < 16:
            continue
        lt = local_time_features(grid.timestamps_utc, ZoneInfo(ctx.timezone))
        profile = build_diurnal_profile(lt.tod_slots, lt.is_weekend, grid.values)
        buckets = lt.is_weekend * SLOTS_PER_DAY + lt.tod_slots
        prepared.append((ctx.series.canonical_id, grid.values - profile.buckets[buckets], grid.timestamps_utc, lt.tod_slots))
    return prepared


def _kalman_objective(
    params: NDArray[np.float64],
    prepared: Sequence[tuple[str, NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]],
    h_steps: int, burn_steps: int, stride_steps: int,
) -> float:
    phi = float(1.0 / (1.0 + math.exp(-float(params[0])))) * 0.98
    level_snr = math.exp(float(np.clip(params[1], -6.0, 2.0)))
    slope_snr = math.exp(float(np.clip(params[2], -9.0, 0.0)))
    total_loss, count = 0.0, 0
    for _, res, ts, tods in prepared:
        z, _, _ = _collect_tod_innovations(res, ts, tods, phi, level_snr, slope_snr, h_steps, burn_steps, stride_steps)
        if z.size > 0:
            total_loss += float(np.sum(np.minimum(z * z, 25.0)))
            count += int(z.size)
    return total_loss / float(count) if count > 0 else 1e6


def _fit_kalman_params(
    prepared: Sequence[tuple[str, NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]],
    h_steps: int, burn_steps: int, stride_steps: int,
) -> tuple[float, float, float]:
    x0 = np.array([2.2, -1.4, -3.9], dtype=np.float64)
    res = minimize(
        _kalman_objective, x0, args=(prepared, h_steps, burn_steps, stride_steps),
        method="Nelder-Mead", options={"maxiter": 40, "xatol": 0.05, "fatol": 0.01},
    )
    p = res.x
    phi = min(0.98, max(0.05, float(1.0 / (1.0 + math.exp(-float(p[0])))) * 0.98))
    return phi, math.exp(float(np.clip(p[1], -6.0, 2.0))), math.exp(float(np.clip(p[2], -9.0, 0.0)))


class FittedKalmanSeasonalForecaster(Forecaster):

    def __init__(
        self,
        config: FittedKalmanConfig,
        *,
        phi: float,
        level_snr: float,
        slope_snr: float,
        tail: EvtConformalTail,
        family_tails: Mapping[str, EvtConformalTail] | None = None,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
        model_version: str = FITTED_KALMAN_MODEL_VERSION,
    ) -> None:
        self._config = config
        self._phi = require_finite_float(phi, "phi")
        self._level_snr = require_finite_float(level_snr, "level_snr")
        self._slope_snr = require_finite_float(slope_snr, "slope_snr")
        self._tail = tail
        self._family_tails = dict(family_tails or {})
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._spec = ForecasterSpec(
            name=FITTED_KALMAN_MODEL_NAME,
            version=model_version,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Fitted 2-state local linear trend Kalman seasonal model with family-scoped ExtremeConformal tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FittedKalmanConfig:
        return self._config

    @property
    def tail(self) -> EvtConformalTail:
        return self._tail

    @property
    def family_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._family_tails

    @property
    def series_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._series_tails

    def to_v1_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "phi": self._phi,
            "level_snr": self._level_snr,
            "slope_snr": self._slope_snr,
            "tail": self._tail.to_dict(),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def to_payload(self) -> dict[str, object]:
        return {
            **self.to_v1_payload(),
            "family_tails": serialize_series_tails(self._family_tails),
        }

    def _predict_point_and_std(
        self, res: NDArray[np.float64], timestamps_utc: NDArray[np.int64],
        tod_slots: NDArray[np.intp], h_steps: int, tgt_tod: int,
    ) -> tuple[float, float]:
        burn_steps = self._config.burn_in_seconds // INTERVAL_SECONDS
        stride_steps = max(1, self._config.innovation_stride_seconds // INTERVAL_SECONDS)
        filtered = _filter_kalman(res, self._phi, self._level_snr, self._slope_snr)
        z_local, _, sigma_tod = _collect_tod_innovations(
            res, timestamps_utc, tod_slots, self._phi, self._level_snr, self._slope_snr,
            h_steps, burn_steps, stride_steps, filtered=filtered,
        )
        lvl, slp, p00, p01, p11 = filtered
        a_h, c_h = _kalman_horizon_factors(self._phi, self._level_snr, self._slope_snr, h_steps)
        sigma_use = float(sigma_tod[tgt_tod]) if z_local.size >= 8 else max(
            compute_series_robust_scale(np.diff(res[np.isfinite(res)])) / math.sqrt(2.0), _SIGMA_EPS
        )
        p_norm = max(float(p00[-1] + 2.0 * a_h * p01[-1] + a_h * a_h * p11[-1] + c_h), 1.0)
        return float(lvl[-1] + a_h * slp[-1]), sigma_use * math.sqrt(p_norm)

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        grid = extract_series_grid(
            context, self._config.predict_lookback_seconds, self._config.normalize_by_active_entities
        )
        if grid.latest_ts is None or grid.latest_val is None:
            return None
        staleness = request.origin_utc - grid.latest_ts
        if staleness > self._config.max_staleness_seconds:
            return None
        tz = ZoneInfo(context.timezone)
        lt = local_time_features(grid.timestamps_utc, tz)
        profile = build_diurnal_profile(lt.tod_slots, lt.is_weekend, grid.values)
        res = grid.values - profile.buckets[lt.is_weekend * SLOTS_PER_DAY + lt.tod_slots]
        h_steps = max(1, (request.target_utc - context.as_of_utc) // INTERVAL_SECONDS)
        tgt_bucket, tgt_tod, _, _ = local_bucket_for_ts(request.target_utc, tz)
        r_hat, pred_std = self._predict_point_and_std(res, grid.timestamps_utc, lt.tod_slots, h_steps, tgt_tod)
        tail = select_series_tail(
            context.series.canonical_id, self._series_tails, self._tail, family_tails=self._family_tails
        )
        pred_kw = (float(profile.buckets[tgt_bucket]) + r_hat + pred_std * predict_tail_quantile(tail, request.target_quantile)) * grid.scale
        meta = (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version, meta,
        )


def _gather_series_innovations(
    prepared: Sequence[tuple[str, NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]],
    phi: float, level_snr: float, slope_snr: float, h_steps: int, burn_steps: int, stride_steps: int,
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.int64]], list[str]]:
    z_parts: list[NDArray[np.float64]] = []
    ts_parts: list[NDArray[np.int64]] = []
    sids: list[str] = []
    for sid, res, ts, tods in prepared:
        z, t_arr, _ = _collect_tod_innovations(res, ts, tods, phi, level_snr, slope_snr, h_steps, burn_steps, stride_steps)
        if z.size > 0:
            z_parts.append(z)
            ts_parts.append(t_arr)
            sids.extend([sid] * int(z.size))
    return z_parts, ts_parts, sids


class FittedKalmanSeasonalTrainable(TrainableForecaster):

    def __init__(self, config: FittedKalmanConfig | None = None, **overrides: object) -> None:
        base = FittedKalmanConfig() if config is None else config
        self._config = FittedKalmanConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=FITTED_KALMAN_MODEL_NAME,
            version=FITTED_KALMAN_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Fitted 2-state local linear trend Kalman seasonal model with family-scoped ExtremeConformal tail.",
        )
        self._train_history = HistorySpec(lookback_seconds=self._config.train_lookback_seconds)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(
            training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile
        )
        h_steps = max(1, horizon_seconds // INTERVAL_SECONDS)
        burn_steps = self._config.burn_in_seconds // INTERVAL_SECONDS
        stride_steps = max(1, max(self._config.innovation_stride_seconds, min(horizon_seconds, 10_800)) // INTERVAL_SECONDS)
        prepared = _prepare_training_residuals(contexts, self._config)
        phi, level_snr, slope_snr = (
            _fit_kalman_params(prepared, h_steps, burn_steps, stride_steps) if prepared else (0.90, 0.25, 0.02)
        )
        z_parts, ts_parts, sids = _gather_series_innovations(
            prepared, phi, level_snr, slope_snr, h_steps, burn_steps, stride_steps
        )
        if not z_parts or sum(int(a.size) for a in z_parts) < self._config.min_train_samples:
            return FittedKalmanSeasonalForecaster(
                self._config, phi=phi, level_snr=level_snr, slope_snr=slope_snr,
                tail=cold_start_tail(1.0, n_eff=1.0), is_cold_start=True,
            )
        cal = fit_family_conformal_tails(
            np.concatenate(z_parts), np.concatenate(ts_parts), sids,
            horizon_seconds=horizon_seconds, use_tod_scaling=False,
        )
        return FittedKalmanSeasonalForecaster(
            self._config, phi=phi, level_snr=level_snr, slope_snr=slope_snr,
            tail=cal.prior_tail, family_tails=cal.family_tails, series_tails=cal.series_tails, is_cold_start=False,
        )


def _deserialize_fitted_kalman(data: Mapping[str, object], model_version: str) -> FittedKalmanSeasonalForecaster:
    raw_cfg = data["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("Invalid FittedKalmanConfig payload")
    return FittedKalmanSeasonalForecaster(
        config=FittedKalmanConfig.from_dict(raw_cfg),
        phi=require_finite_float(data["phi"], "phi"),
        level_snr=require_finite_float(data["level_snr"], "level_snr"),
        slope_snr=require_finite_float(data["slope_snr"], "slope_snr"),
        tail=EvtConformalTail.from_dict(data["tail"]),  # type: ignore[arg-type]
        family_tails=deserialize_series_tails(data.get("family_tails")) if model_version == FITTED_KALMAN_MODEL_VERSION else {},
        series_tails=deserialize_series_tails(data.get("series_tails")),
        is_cold_start=bool(data.get("is_cold_start", False)),
        model_version=model_version,
    )


class FittedKalmanSeasonalV1Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FITTED_KALMAN_MODEL_NAME

    @property
    def model_version(self) -> str:
        return _FITTED_KALMAN_V1_VERSION

    @property
    def format_version(self) -> str:
        return _FITTED_KALMAN_V1_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FittedKalmanSeasonalForecaster):
            raise TypeError(f"Expected FittedKalmanSeasonalForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.version != _FITTED_KALMAN_V1_VERSION:
            raise ValueError(f"FittedKalmanSeasonalV1Codec cannot serialize version {forecaster.spec.version!r}")
        return json.dumps(forecaster.to_v1_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FittedKalmanSeasonalForecaster:
        data = decode_v1_json(payload, manifest.format_version, "FittedKalmanSeasonalForecaster")
        return _deserialize_fitted_kalman(data, _FITTED_KALMAN_V1_VERSION)


class FittedKalmanSeasonalCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FITTED_KALMAN_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FITTED_KALMAN_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FITTED_KALMAN_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FittedKalmanSeasonalForecaster):
            raise TypeError(f"Expected FittedKalmanSeasonalForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.version != FITTED_KALMAN_MODEL_VERSION:
            raise ValueError(f"FittedKalmanSeasonalCodec cannot serialize version {forecaster.spec.version!r}")
        return encode_versioned_json(forecaster.to_payload(), FITTED_KALMAN_FORMAT_VERSION)

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FittedKalmanSeasonalForecaster:
        data = decode_versioned_json(
            payload, manifest.format_version, FITTED_KALMAN_FORMAT_VERSION, "FittedKalmanSeasonalForecaster"
        )
        return _deserialize_fitted_kalman(data, FITTED_KALMAN_MODEL_VERSION)


def _build_fitted_kalman(params: Mapping[str, object]) -> TrainableForecaster:
    return FittedKalmanSeasonalTrainable(None, **params) if params else FittedKalmanSeasonalTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=FittedKalmanSeasonalTrainable().spec,
    factory=_build_fitted_kalman,
    codecs=(FittedKalmanSeasonalV1Codec(), FittedKalmanSeasonalCodec()),
)
