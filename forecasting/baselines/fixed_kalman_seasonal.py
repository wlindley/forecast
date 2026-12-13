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
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    SeriesHistory,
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
_MAX_GPD_XI = 0.30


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

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None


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
