from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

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
    fit_evt_conformal_tail,
    predict_tail_quantile,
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
FITTED_KALMAN_MODEL_VERSION = "1"
FITTED_KALMAN_FORMAT_VERSION = "1"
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


def _kalman_horizon_factors(phi: float, level_snr: float, slope_snr: float, h_steps: int) -> tuple[float, float]:
    a_h = (phi * (1.0 - phi**h_steps) / (1.0 - phi)) if abs(1.0 - phi) > 1e-6 else float(h_steps)
    p00, p01, p11 = 0.0, 0.0, 0.0
    phi2 = phi * phi
    for _ in range(min(h_steps, 4096)):
        p00 = p00 + 2.0 * phi * p01 + phi2 * p11 + level_snr
        p01 = phi * (p01 + phi * p11)
        p11 = phi2 * p11 + slope_snr
    if h_steps > 4096:
        p00 += float(h_steps - 4096) * (level_snr + slope_snr / max(1.0 - phi2, 1e-4))
    return a_h, max(p00, 1e-6)


def _filter_kalman(
    residuals: NDArray[np.float64], phi: float, level_snr: float, slope_snr: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n, phi2 = residuals.size, phi * phi
    lvl, slp = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    p00, p01 = np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    p11 = np.full(n, slope_snr / max(1.0 - phi2, 1e-4), dtype=np.float64)
    l_cur, b_cur, c00, c01, c11, started = 0.0, 0.0, 1.0, 0.0, float(p11[0]), False
    for i in range(n):
        val = float(residuals[i])
        if not started:
            if math.isfinite(val):
                l_cur, started = val, True
        else:
            l_p, b_p = l_cur + phi * b_cur, phi * b_cur
            q00 = c00 + 2.0 * phi * c01 + phi2 * c11 + level_snr
            q01, q11 = phi * (c01 + phi * c11), phi2 * c11 + slope_snr
            if math.isfinite(val):
                inv_s, inn = 1.0 / (q00 + 1.0), val - l_p
                l_cur, b_cur = l_p + q00 * inv_s * inn, b_p + q01 * inv_s * inn
                c00, c01, c11 = q00 * inv_s, q01 * inv_s, max(0.0, q11 - (q01 * q01) * inv_s)
            else:
                l_cur, b_cur, c00, c01, c11 = l_p, b_p, q00, q01, q11
        lvl[i], slp[i], p00[i], p01[i], p11[i] = l_cur, b_cur, c00, c01, c11
    return lvl, slp, p00, p01, p11


def _collect_innovations(
    residuals: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    sigma_obs: float,
    phi: float,
    level_snr: float,
    slope_snr: float,
    h_steps: int,
    burn_steps: int,
    stride_steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    if residuals.size <= burn_steps + h_steps:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    lvl, slp, p00, p01, p11 = _filter_kalman(residuals, phi, level_snr, slope_snr)
    a_h, c_h = _kalman_horizon_factors(phi, level_snr, slope_snr, h_steps)
    idx = np.arange(burn_steps, residuals.size - h_steps, stride_steps, dtype=np.intp)
    fut = residuals[idx + h_steps]
    pred = lvl[idx] + a_h * slp[idx]
    p_norm = np.maximum(p00[idx] + 2.0 * a_h * p01[idx] + (a_h * a_h) * p11[idx] + c_h, 1.0)
    std = np.maximum(sigma_obs * np.sqrt(p_norm), _SIGMA_EPS)
    mask = np.isfinite(fut) & np.isfinite(pred)
    return ((fut[mask] - pred[mask]) / std[mask]), timestamps_utc[idx[mask]]


def _prepare_training_residuals(
    contexts: Sequence[ForecastContext], config: FittedKalmanConfig
) -> list[tuple[NDArray[np.float64], NDArray[np.int64], float]]:
    prepared: list[tuple[NDArray[np.float64], NDArray[np.int64], float]] = []
    for ctx in contexts:
        grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
        if grid.values.size < 16:
            continue
        lt = local_time_features(grid.timestamps_utc, ZoneInfo(ctx.timezone))
        profile = build_diurnal_profile(lt.tod_slots, lt.is_weekend, grid.values)
        buckets = lt.is_weekend * SLOTS_PER_DAY + lt.tod_slots
        res = grid.values - profile.buckets[buckets]
        sigma_obs = compute_series_robust_scale(np.diff(res[np.isfinite(res)])) / math.sqrt(2.0)
        prepared.append((res, grid.timestamps_utc, max(sigma_obs, _SIGMA_EPS)))
    return prepared


def _kalman_objective(
    params: NDArray[np.float64],
    prepared: Sequence[tuple[NDArray[np.float64], NDArray[np.int64], float]],
    h_steps: int,
    burn_steps: int,
    stride_steps: int,
) -> float:
    phi = float(1.0 / (1.0 + math.exp(-float(params[0])))) * 0.98
    level_snr = math.exp(float(np.clip(params[1], -6.0, 2.0)))
    slope_snr = math.exp(float(np.clip(params[2], -9.0, 0.0)))
    total_loss, count = 0.0, 0
    for res, ts, sig in prepared:
        z, _ = _collect_innovations(res, ts, sig, phi, level_snr, slope_snr, h_steps, burn_steps, stride_steps)
        if z.size > 0:
            total_loss += float(np.sum(np.minimum(z * z, 25.0)))
            count += int(z.size)
    return total_loss / float(count) if count > 0 else 1e6


def _fit_kalman_params(
    prepared: Sequence[tuple[NDArray[np.float64], NDArray[np.int64], float]],
    h_steps: int,
    burn_steps: int,
    stride_steps: int,
) -> tuple[float, float, float]:
    x0 = np.array([2.2, -1.4, -3.9], dtype=np.float64)
    res = minimize(
        _kalman_objective, x0, args=(prepared, h_steps, burn_steps, stride_steps),
        method="Nelder-Mead", options={"maxiter": 40, "xatol": 0.05, "fatol": 0.01},
    )
    p = res.x
    phi = min(0.98, max(0.05, float(1.0 / (1.0 + math.exp(-float(p[0])))) * 0.98))
    level_snr = math.exp(float(np.clip(p[1], -6.0, 2.0)))
    slope_snr = math.exp(float(np.clip(p[2], -9.0, 0.0)))
    return phi, level_snr, slope_snr


class FittedKalmanSeasonalForecaster(Forecaster):

    def __init__(
        self,
        config: FittedKalmanConfig,
        *,
        phi: float,
        level_snr: float,
        slope_snr: float,
        tail: EvtConformalTail,
        is_cold_start: bool = False,
    ) -> None:
        self._config = config
        self._phi = require_finite_float(phi, "phi")
        self._level_snr = require_finite_float(level_snr, "level_snr")
        self._slope_snr = require_finite_float(slope_snr, "slope_snr")
        self._tail = tail
        self._is_cold_start = is_cold_start
        self._spec = ForecasterSpec(
            name=FITTED_KALMAN_MODEL_NAME,
            version=FITTED_KALMAN_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Fitted 2-state local linear trend Kalman seasonal model with EVT-conformal tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FittedKalmanConfig:
        return self._config

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "phi": self._phi,
            "level_snr": self._level_snr,
            "slope_snr": self._slope_snr,
            "tail": self._tail.to_dict(),
            "is_cold_start": self._is_cold_start,
        }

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
        buckets = lt.is_weekend * SLOTS_PER_DAY + lt.tod_slots
        res = grid.values - profile.buckets[buckets]
        sigma_obs = max(compute_series_robust_scale(np.diff(res[np.isfinite(res)])) / math.sqrt(2.0), _SIGMA_EPS)
        lvl, slp, p00, p01, p11 = _filter_kalman(res, self._phi, self._level_snr, self._slope_snr)
        h_steps = max(1, (request.target_utc - context.as_of_utc) // INTERVAL_SECONDS)
        a_h, c_h = _kalman_horizon_factors(self._phi, self._level_snr, self._slope_snr, h_steps)
        tgt_bucket, _, _, _ = local_bucket_for_ts(request.target_utc, tz)
        seas_tgt = float(profile.buckets[tgt_bucket])
        r_hat = float(lvl[-1] + a_h * slp[-1])
        pred_std = sigma_obs * math.sqrt(max(float(p00[-1] + 2.0 * a_h * p01[-1] + a_h * a_h * p11[-1] + c_h), 1.0))
        z_q = predict_tail_quantile(self._tail, request.target_quantile)
        pred_kw = (seas_tgt + r_hat + pred_std * z_q) * grid.scale
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version,
            (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness))),
        )


class FittedKalmanSeasonalTrainable(TrainableForecaster):

    def __init__(self, config: FittedKalmanConfig | None = None, **overrides: object) -> None:
        base = FittedKalmanConfig() if config is None else config
        self._config = FittedKalmanConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=FITTED_KALMAN_MODEL_NAME,
            version=FITTED_KALMAN_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Fitted 2-state local linear trend Kalman seasonal model with EVT-conformal tail.",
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
        stride_sec = max(self._config.innovation_stride_seconds, min(horizon_seconds, 10_800))
        stride_steps = max(1, stride_sec // INTERVAL_SECONDS)
        prepared = _prepare_training_residuals(contexts, self._config)
        z_parts: list[NDArray[np.float64]] = []
        ts_parts: list[NDArray[np.int64]] = []
        phi, level_snr, slope_snr = (
            _fit_kalman_params(prepared, h_steps, burn_steps, stride_steps) if prepared else (0.90, 0.25, 0.02)
        )
        for res, ts, sig in prepared:
            z, t_arr = _collect_innovations(res, ts, sig, phi, level_snr, slope_snr, h_steps, burn_steps, stride_steps)
            if z.size > 0:
                z_parts.append(z)
                ts_parts.append(t_arr)
        if not z_parts or sum(int(a.size) for a in z_parts) < self._config.min_train_samples:
            return FittedKalmanSeasonalForecaster(
                self._config, phi=phi, level_snr=level_snr, slope_snr=slope_snr,
                tail=cold_start_tail(1.0), is_cold_start=True,
            )
        tail = fit_evt_conformal_tail(np.concatenate(z_parts), np.concatenate(ts_parts), cluster_gap_seconds=horizon_seconds)
        return FittedKalmanSeasonalForecaster(
            self._config, phi=phi, level_snr=level_snr, slope_snr=slope_snr, tail=tail, is_cold_start=False
        )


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
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FittedKalmanSeasonalForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid FittedKalmanSeasonalForecaster payload")
        return FittedKalmanSeasonalForecaster(
            config=FittedKalmanConfig.from_dict(data["config"]),
            phi=require_finite_float(data["phi"], "phi"),
            level_snr=require_finite_float(data["level_snr"], "level_snr"),
            slope_snr=require_finite_float(data["slope_snr"], "slope_snr"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_fitted_kalman(params: Mapping[str, object]) -> TrainableForecaster:
    return FittedKalmanSeasonalTrainable(None, **params) if params else FittedKalmanSeasonalTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=FittedKalmanSeasonalTrainable().spec,
    factory=_build_fitted_kalman,
    codecs=(FittedKalmanSeasonalCodec(),),
)
