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
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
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
    max_gpd_shape: float = 0.35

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

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None
