from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
from forecast_data import INTERVAL_SECONDS, validate_identifier
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.baselines._hedge_eval import (
    CausalProfiles,
    SharedHistory,
    build_causal_profiles,
    build_shared_history,
    eval_diurnal_ratio,
    eval_generic_member,
    eval_persistence,
    eval_persistence_residual_quantile,
    eval_ramp_blended_seasonal,
    eval_seasonal_quantile,
)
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.scoring import pinball_loss

PINBALL_HEDGE_ENSEMBLE_MODEL_NAME = "pinball_hedge_ensemble"
PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION = "1"
PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION = "1"

DEFAULT_MEMBERS: tuple[str, ...] = (
    "diurnal_ratio",
    "ramp_blended_seasonal",
    "persistence_residual_quantile",
    "seasonal_quantile",
)
DEFAULT_EVAL_WINDOW_SECONDS = 864_000
DEFAULT_EVAL_STRIDE_SECONDS = 3_600
DEFAULT_DECAY_HALF_LIFE_DAYS = 3.0
DEFAULT_ETA = 3.0

_SECONDS_PER_DAY = 86_400.0
_MAD_SCALE = 1.4826
_FAST_EVAL_NAMES: frozenset[str] = frozenset({
    "persistence",
    "diurnal_ratio",
    "ramp_blended_seasonal",
    "persistence_residual_quantile",
    "seasonal_quantile",
})
_BUILTIN_FACTORIES: dict[str, Callable[[], Forecaster]] = {
    "diurnal_ratio": DiurnalRatioForecaster,
    "knn_trajectory_analog": KnnTrajectoryAnalogForecaster,
    "persistence": PersistenceForecaster,
    "persistence_residual_quantile": PersistenceResidualQuantileForecaster,
    "ramp_blended_seasonal": RampBlendedSeasonalForecaster,
    "seasonal_quantile": SeasonalQuantileForecaster,
}


def _require_pos_float(value: object, name: str) -> float:
    num = require_finite_float(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be > 0, got {num!r}")
    return num


def _validate_members(raw: object) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError(f"members must be a non-empty sequence of model names, got {raw!r}")
    validated: list[str] = []
    seen: set[str] = set()
    for item in raw:
        name = validate_identifier(item, "member")
        if name == PINBALL_HEDGE_ENSEMBLE_MODEL_NAME:
            raise ValueError(f"Ensemble cannot include itself as a member: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate ensemble member: {name!r}")
        seen.add(name)
        validated.append(name)
    return tuple(validated)


@dataclass(frozen=True)
class PinballHedgeEnsembleConfig:

    members: tuple[str, ...] = DEFAULT_MEMBERS
    eval_window_seconds: int = DEFAULT_EVAL_WINDOW_SECONDS
    eval_stride_seconds: int = DEFAULT_EVAL_STRIDE_SECONDS
    decay_half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS
    eta: float = DEFAULT_ETA

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", _validate_members(self.members))
        win = require_aligned_span(self.eval_window_seconds, "eval_window_seconds", allow_zero=False)
        stride = require_aligned_span(self.eval_stride_seconds, "eval_stride_seconds", allow_zero=False)
        if stride > win:
            raise ValueError(f"eval_stride_seconds ({stride}) must be <= eval_window_seconds ({win})")
        object.__setattr__(self, "decay_half_life_days", _require_pos_float(self.decay_half_life_days, "decay_half_life_days"))
        object.__setattr__(self, "eta", _require_pos_float(self.eta, "eta"))

    def to_dict(self) -> dict[str, object]:
        return {
            "members": list(self.members),
            "eval_window_seconds": self.eval_window_seconds,
            "eval_stride_seconds": self.eval_stride_seconds,
            "decay_half_life_days": self.decay_half_life_days,
            "eta": self.eta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PinballHedgeEnsembleConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid PinballHedgeEnsembleConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(PinballHedgeEnsembleConfig))


def _resolve_config(
    config: PinballHedgeEnsembleConfig | None, overrides: Mapping[str, object]
) -> PinballHedgeEnsembleConfig:
    if config is not None and not isinstance(config, PinballHedgeEnsembleConfig):
        raise TypeError(f"config must be PinballHedgeEnsembleConfig, got {type(config).__name__}")
    base = config if config is not None else PinballHedgeEnsembleConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown PinballHedgeEnsembleConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return PinballHedgeEnsembleConfig.from_dict(merged)


def _resolve_members(
    config: PinballHedgeEnsembleConfig,
    member_forecasters: Sequence[Forecaster] | None,
    registry: ForecasterRegistry | None,
) -> tuple[tuple[Forecaster, ...], frozenset[str]]:
    if member_forecasters is not None:
        return _validate_injected_members(config, member_forecasters), frozenset()
    if registry is not None:
        if not isinstance(registry, ForecasterRegistry):
            raise TypeError(f"registry must be ForecasterRegistry, got {type(registry).__name__}")
        return tuple(registry.create(name) for name in config.members), frozenset()
    resolved: list[Forecaster] = []
    fast_names: set[str] = set()
    ext_reg: ForecasterRegistry | None = None
    for name in config.members:
        factory = _BUILTIN_FACTORIES.get(name)
        if factory is not None:
            resolved.append(factory())
            if name in _FAST_EVAL_NAMES:
                fast_names.add(name)
        else:
            if ext_reg is None:
                ext_reg = default_registry()
            resolved.append(ext_reg.create(name))
    return tuple(resolved), frozenset(fast_names)


