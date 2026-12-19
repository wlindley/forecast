from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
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
    validate_can_predict_args,
    validate_predict_inputs,
)
from forecasting.baselines._evt_math import (
    GpdFit,
    compute_tod_sigma,
    decluster_exceedances,
    fit_gpd_pwm,
    gpd_quantile,
    local_hours,
    small_sample_tail_quantile,
)
from forecasting.baselines._evt_residuals import collect_causal_residuals
from forecasting.baselines.diurnal_ratio import DiurnalRatioForecaster
from forecasting.baselines.knn_trajectory_analog import KnnTrajectoryAnalogForecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import PersistenceResidualQuantileForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalForecaster
from forecasting.baselines.seasonal_quantile import SeasonalQuantileForecaster
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)

EVT_POT_RESIDUAL_MODEL_NAME = "evt_pot_residual"
EVT_POT_RESIDUAL_MODEL_VERSION = "1"
EVT_POT_RESIDUAL_FORMAT_VERSION = "1"
DEFAULT_BASE_MODEL = "diurnal_ratio"
DEFAULT_LOOKBACK_SECONDS = 42 * 86_400
DEFAULT_THRESHOLD_QUANTILE = 0.92
DEFAULT_STRIDE_SECONDS = 3_600
DEFAULT_XI_BOUNDS: tuple[float, float] = (-0.2, 0.5)
DEFAULT_MIN_EXCEEDANCES = 10
_MIN_RESIDUALS = 5

_BASE_MODEL_FACTORIES: Mapping[str, Callable[[], Forecaster]] = {
    "diurnal_ratio": DiurnalRatioForecaster,
    "knn_trajectory_analog": KnnTrajectoryAnalogForecaster,
    "persistence": PersistenceForecaster,
    "persistence_residual_quantile": PersistenceResidualQuantileForecaster,
    "ramp_blended_seasonal": RampBlendedSeasonalForecaster,
    "seasonal_quantile": SeasonalQuantileForecaster,
}


def _validate_xi_bounds(value: object) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"xi_bounds must be a 2-element (lo, hi) pair, got {value!r}")
    lo = require_finite_float(value[0], "xi_bounds[0]")
    hi = require_finite_float(value[1], "xi_bounds[1]")
    if not (-1.0 < lo <= hi < 1.0):
        raise ValueError(f"xi_bounds must satisfy -1.0 < lo <= hi < 1.0, got ({lo}, {hi})")
    return (lo, hi)


def _validate_tail_params(
    lookback_seconds: int, threshold_quantile: float, stride_seconds: int, xi_bounds: object, min_exceedances: int
) -> tuple[int, float, int, tuple[float, float], int]:
    lb = require_aligned_span(lookback_seconds, "lookback_seconds", allow_zero=False)
    stride = require_aligned_span(stride_seconds, "stride_seconds", allow_zero=False)
    if stride > lb:
        raise ValueError(f"stride_seconds ({stride}) must be <= lookback_seconds ({lb})")
    thr = require_finite_float(threshold_quantile, "threshold_quantile")
    if not (0.5 < thr < 1.0):
        raise ValueError(f"threshold_quantile must be strictly in (0.5, 1.0), got {thr!r}")
    bounds = _validate_xi_bounds(xi_bounds)
    min_ex = require_pos_int(min_exceedances, "min_exceedances")
    if min_ex < 2:
        raise ValueError(f"min_exceedances must be >= 2, got {min_ex!r}")
    return lb, thr, stride, bounds, min_ex


@dataclass(frozen=True)
class EvtPotResidualConfig:
    base_model: str = DEFAULT_BASE_MODEL
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    threshold_quantile: float = DEFAULT_THRESHOLD_QUANTILE
    stride_seconds: int = DEFAULT_STRIDE_SECONDS
    xi_bounds: tuple[float, float] = DEFAULT_XI_BOUNDS
    min_exceedances: int = DEFAULT_MIN_EXCEEDANCES

    def __post_init__(self) -> None:
        if not isinstance(self.base_model, str) or self.base_model not in _BASE_MODEL_FACTORIES:
            raise ValueError(f"Unsupported base_model {self.base_model!r}; expected one of {sorted(_BASE_MODEL_FACTORIES)}")
        lb, thr, stride, bounds, min_ex = _validate_tail_params(
            self.lookback_seconds, self.threshold_quantile, self.stride_seconds, self.xi_bounds, self.min_exceedances
        )
        object.__setattr__(self, "lookback_seconds", lb)
        object.__setattr__(self, "threshold_quantile", thr)
        object.__setattr__(self, "stride_seconds", stride)
        object.__setattr__(self, "xi_bounds", bounds)
        object.__setattr__(self, "min_exceedances", min_ex)

    def to_dict(self) -> dict[str, object]:
        return {
            "base_model": self.base_model, "lookback_seconds": self.lookback_seconds,
            "threshold_quantile": self.threshold_quantile, "stride_seconds": self.stride_seconds,
            "xi_bounds": [self.xi_bounds[0], self.xi_bounds[1]], "min_exceedances": self.min_exceedances,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> EvtPotResidualConfig:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid EvtPotResidualConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


def _resolve_config(config: EvtPotResidualConfig | None, overrides: Mapping[str, object]) -> EvtPotResidualConfig:
    if config is not None and not isinstance(config, EvtPotResidualConfig):
        raise TypeError(f"config must be EvtPotResidualConfig, got {type(config).__name__}")
    base = config if config is not None else EvtPotResidualConfig()
    if not overrides:
        return base
    unknown = set(overrides) - {f.name for f in fields(EvtPotResidualConfig)}
    if unknown:
        raise ValueError(f"Unknown EvtPotResidualConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return EvtPotResidualConfig.from_dict(merged)


def _build_metadata(
    base_name: str, tail_mode: str, residual_count: int, exceedance_count: int, sigma_tod_kw: float, fit: GpdFit | None
) -> tuple[tuple[str, str], ...]:
    meta: list[tuple[str, str]] = [
        ("base_model", base_name), ("tail_mode", tail_mode),
        ("residual_count", str(residual_count)), ("exceedance_count", str(exceedance_count)),
        ("sigma_tod_kw", f"{sigma_tod_kw:.6f}"),
    ]
    if fit is not None:
        meta.extend((
            ("gpd_threshold_z", f"{fit.threshold:.6f}"), ("gpd_beta", f"{fit.beta:.6f}"),
            ("gpd_xi", f"{fit.xi:.6f}"), ("gpd_xi_clamped", "true" if fit.clamped else "false"),
        ))
    return tuple(meta)


class EvtPotResidualWrapper(Forecaster):

    def __init__(
        self, base: Forecaster, *, lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS,
        threshold_quantile: float = DEFAULT_THRESHOLD_QUANTILE, stride_seconds: int = DEFAULT_STRIDE_SECONDS,
        xi_bounds: tuple[float, float] = DEFAULT_XI_BOUNDS, min_exceedances: int = DEFAULT_MIN_EXCEEDANCES,
        model_name: str | None = None, model_version: str = EVT_POT_RESIDUAL_MODEL_VERSION,
    ) -> None:
        if not isinstance(base, Forecaster):
            raise TypeError(f"base must implement Forecaster, got {type(base).__name__}")
        lb, thr, stride, bounds, min_ex = _validate_tail_params(
            lookback_seconds, threshold_quantile, stride_seconds, xi_bounds, min_exceedances
        )
        self._base, self._lookback_seconds, self._threshold_quantile = base, lb, thr
        self._stride_seconds, self._xi_bounds, self._min_exceedances = stride, bounds, min_ex
        base_hist = base.spec.history
        self._spec = ForecasterSpec(
            name=model_name or EVT_POT_RESIDUAL_MODEL_NAME, version=model_version,
            history=HistorySpec(
                lookback_seconds=max(lb, base_hist.lookback_seconds) + INTERVAL_SECONDS,
                covariates=base_hist.covariates, include_children=base_hist.include_children,
                children_lookback_seconds=base_hist.children_lookback_seconds,
            ),
            description="Stateless EVT Peaks-Over-Threshold GPD residual tail wrapper.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def base(self) -> Forecaster:
        return self._base

    @property
    def lookback_seconds(self) -> int:
        return self._lookback_seconds

    @property
    def threshold_quantile(self) -> float:
        return self._threshold_quantile

    @property
    def stride_seconds(self) -> int:
        return self._stride_seconds

    @property
    def xi_bounds(self) -> tuple[float, float]:
        return self._xi_bounds

    @property
    def min_exceedances(self) -> int:
        return self._min_exceedances

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        horizon, available = validate_can_predict_args(
            horizon_seconds, available_history_seconds=available_history_seconds
        )
        base_ok, base_reason = self._base.can_predict(horizon, available_history_seconds=available)
        if not base_ok:
            return (False, f"base model {self._base.spec.name}: {base_reason}")
        effective_lb = self._lookback_seconds if available is None else min(self._lookback_seconds, available)
        min_tail_span = max(14 * 86_400, self._min_exceedances * self._stride_seconds)
        remaining = effective_lb - horizon
        if remaining < min_tail_span:
            return (
                False,
                f"residual window ({effective_lb}s) minus horizon ({horizon}s) leaves {remaining}s (< {min_tail_span}s)",
            )
        return (True, None)

    def _compute_tail_quantile(
        self, target_ts: NDArray[np.int64], z: NDArray[np.float64], target_quantile: float
    ) -> tuple[float, str, int, GpdFit | None]:
        if target_quantile <= self._threshold_quantile:
            return float(np.quantile(z, target_quantile)), "empirical", 0, None
        u = float(np.quantile(z, self._threshold_quantile))
        y_ex = decluster_exceedances(target_ts, z, u, self._stride_seconds)
        cluster_rate = float(y_ex.size) / float(z.size)
        if y_ex.size >= self._min_exceedances and (1.0 - target_quantile) < cluster_rate:
            fit = fit_gpd_pwm(y_ex, u, self._xi_bounds)
            q_gpd = gpd_quantile(fit, target_quantile, self._threshold_quantile, exceedance_rate=cluster_rate)
            return q_gpd, "gpd_pwm", int(y_ex.size), fit
        q_fb = small_sample_tail_quantile(z, u, target_quantile, self._threshold_quantile)
        return q_fb, "empirical_max_fallback", int(y_ex.size), None

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        batch = collect_causal_residuals(
            self._base, context, request, self._lookback_seconds, self._stride_seconds
        )
        if batch is None or batch.residuals.size < _MIN_RESIDUALS:
            return None
        tz = ZoneInfo(context.timezone)
        sigma_tod = compute_tod_sigma(batch.target_timestamps_utc, batch.residuals, tz)
        res_hours = local_hours(batch.target_timestamps_utc, tz)
        tgt_hour = int(local_hours(np.array([request.target_utc], dtype=np.int64), tz)[0])
        z = batch.residuals / sigma_tod[res_hours]
        q_z, tail_mode, n_ex, fit = self._compute_tail_quantile(batch.target_timestamps_utc, z, request.target_quantile)
        target_sigma = float(sigma_tod[tgt_hour])
        predicted_kw = (batch.point_forecast + target_sigma * q_z) * batch.scale
        if not math.isfinite(predicted_kw):
            return None
        metadata = _build_metadata(
            self._base.spec.name, tail_mode, int(batch.residuals.size), n_ex, target_sigma * batch.scale, fit
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=metadata,
        )


class EvtPotResidualForecaster(EvtPotResidualWrapper):

    def __init__(self, config: EvtPotResidualConfig | None = None, **overrides: object) -> None:
        resolved = _resolve_config(config, overrides)
        self._config = resolved
        super().__init__(
            _BASE_MODEL_FACTORIES[resolved.base_model](),
            lookback_seconds=resolved.lookback_seconds, threshold_quantile=resolved.threshold_quantile,
            stride_seconds=resolved.stride_seconds, xi_bounds=resolved.xi_bounds,
            min_exceedances=resolved.min_exceedances, model_name=EVT_POT_RESIDUAL_MODEL_NAME,
            model_version=EVT_POT_RESIDUAL_MODEL_VERSION,
        )

    @property
    def config(self) -> EvtPotResidualConfig:
        return self._config


class EvtPotResidualCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return EVT_POT_RESIDUAL_MODEL_NAME

    @property
    def model_version(self) -> str:
        return EVT_POT_RESIDUAL_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return EVT_POT_RESIDUAL_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, EvtPotResidualForecaster):
            raise TypeError(f"Expected EvtPotResidualForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": EVT_POT_RESIDUAL_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> EvtPotResidualForecaster:
        if manifest.format_version != EVT_POT_RESIDUAL_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != EVT_POT_RESIDUAL_FORMAT_VERSION:
            raise ValueError(f"Invalid EvtPotResidualForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid EvtPotResidualConfig payload: {raw_cfg!r}")
        return EvtPotResidualForecaster(EvtPotResidualConfig.from_dict(raw_cfg))


def _build_evt_pot_residual(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return EvtPotResidualForecaster()
    return EvtPotResidualForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=EvtPotResidualForecaster().spec,
    factory=_build_evt_pot_residual,
    codecs=(EvtPotResidualCodec(),),
)

__all__ = [
    "DEFAULT_BASE_MODEL", "DEFAULT_LOOKBACK_SECONDS", "DEFAULT_MIN_EXCEEDANCES",
    "DEFAULT_STRIDE_SECONDS", "DEFAULT_THRESHOLD_QUANTILE", "DEFAULT_XI_BOUNDS",
    "EVT_POT_RESIDUAL_FORMAT_VERSION", "EVT_POT_RESIDUAL_MODEL_NAME", "EVT_POT_RESIDUAL_MODEL_VERSION",
    "REGISTRATION", "EvtPotResidualCodec", "EvtPotResidualConfig", "EvtPotResidualForecaster",
    "EvtPotResidualWrapper", "GpdFit", "compute_tod_sigma", "decluster_exceedances",
    "fit_gpd_pwm", "gpd_quantile", "local_hours", "small_sample_tail_quantile",
]
