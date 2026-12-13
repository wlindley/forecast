"""Split registry for direct `Forecaster`s, `TrainableForecaster`s, and `ForecasterCodec`s.

User docs:
    Call `default_registry()` to construct a registry pre-populated with
    built-in baselines (`"persistence"`, `"persistence_residual_quantile"`,
    `"seasonal_quantile"`, `"ramp_blended_seasonal"`, `"diurnal_ratio"`,
    `"knn_trajectory_analog"`) and their versioned JSON codecs. Use
    `create(name, params)` for prediction-ready `Forecaster`s,
    `create_trainable(name, params)` for unfitted `TrainableForecaster`
    blueprints, and pass the registry directly as `codecs` to
    `LocalForecasterStore` / `InMemoryForecasterStore`.

Maintainer docs:
    Depends on `forecasting.models`, `forecasting.base`, and built-in model
    modules (`forecasting.baselines.persistence`,
    `forecasting.baselines.persistence_residual_quantile`,
    `forecasting.baselines.seasonal_quantile`,
    `forecasting.baselines.ramp_blended_seasonal`,
    `forecasting.baselines.diurnal_ratio`,
    `forecasting.baselines.knn_trajectory_analog`). Keep concrete model imports
    isolated here so runners and evaluators stay model-agnostic.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeVar

from forecasting.base import CodecLookup, Forecaster, ForecasterCodec, TrainableForecaster
from forecasting.baselines.diurnal_ratio import DiurnalRatioCodec, DiurnalRatioForecaster
from forecasting.baselines.knn_trajectory_analog import (
    KnnTrajectoryAnalogCodec,
    KnnTrajectoryAnalogConfig,
    KnnTrajectoryAnalogForecaster,
)
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import (
    PARAM_KEYS as _PRQ_PARAM_KEYS,
    PersistenceResidualQuantileCodec,
    PersistenceResidualQuantileForecaster,
)
from forecasting.baselines.ramp_blended_seasonal import (
    RAMP_BLENDED_SEASONAL_PARAM_KEYS,
    RampBlendedSeasonalCodec,
    RampBlendedSeasonalForecaster,
)
from forecasting.baselines.seasonal_quantile import SeasonalQuantileCodec, SeasonalQuantileForecaster
from forecasting.models import ForecasterSpec

ForecasterFactory = Callable[[Mapping[str, object]], Forecaster]
TrainableForecasterFactory = Callable[[Mapping[str, object]], TrainableForecaster]
_TModel = TypeVar("_TModel", Forecaster, TrainableForecaster)


def _register_entry(
    specs: dict[str, ForecasterSpec], factories: dict[str, Callable[[Mapping[str, object]], _TModel]],
    spec: ForecasterSpec, factory: Callable[[Mapping[str, object]], _TModel], kind: str,
) -> None:
    if not isinstance(spec, ForecasterSpec):
        raise TypeError(f"spec must be ForecasterSpec, got {type(spec).__name__}")
    if spec.name in specs:
        raise ValueError(f"Duplicate {kind} registration: {spec.name!r}")
    specs[spec.name] = spec
    factories[spec.name] = factory


def _create_entry(
    factories: dict[str, Callable[[Mapping[str, object]], _TModel]], name: str,
    params: Mapping[str, object] | None, expected: type[object],
) -> _TModel:
    if name not in factories:
        raise KeyError(name)
    instance = factories[name](params or {})
    if not isinstance(instance, expected):
        raise TypeError(f"Factory for {name!r} returned {type(instance).__name__}, expected {expected.__name__}")
    if instance.spec.name != name:
        raise ValueError(f"Factory for {name!r} returned mismatched spec.name={instance.spec.name!r}")
    return instance


class ForecasterRegistry(CodecLookup):
    """Ordered registry separating direct forecasters, trainable blueprints, and codecs."""

    def __init__(self) -> None:
        self._specs: dict[str, ForecasterSpec] = {}
        self._factories: dict[str, ForecasterFactory] = {}
        self._trainable_specs: dict[str, ForecasterSpec] = {}
        self._trainable_factories: dict[str, TrainableForecasterFactory] = {}
        self._codecs: dict[tuple[str, str], ForecasterCodec] = {}

    def register(self, spec: ForecasterSpec, factory: ForecasterFactory) -> None:
        _register_entry(self._specs, self._factories, spec, factory, "forecaster")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._specs.values())

    def get_spec(self, name: str) -> ForecasterSpec:
        return self._specs[name]

    def create(self, name: str, params: Mapping[str, object] | None = None) -> Forecaster:
        return _create_entry(self._factories, name, params, Forecaster)

    def register_trainable(self, spec: ForecasterSpec, factory: TrainableForecasterFactory) -> None:
        _register_entry(self._trainable_specs, self._trainable_factories, spec, factory, "trainable forecaster")

    @property
    def trainable_names(self) -> tuple[str, ...]:
        return tuple(self._trainable_specs)

    @property
    def trainable_specs(self) -> tuple[ForecasterSpec, ...]:
        return tuple(self._trainable_specs.values())

    def get_trainable_spec(self, name: str) -> ForecasterSpec:
        return self._trainable_specs[name]

    def create_trainable(self, name: str, params: Mapping[str, object] | None = None) -> TrainableForecaster:
        return _create_entry(self._trainable_factories, name, params, TrainableForecaster)

    def register_codec(self, codec: ForecasterCodec) -> None:
        if not isinstance(codec, ForecasterCodec):
            raise TypeError(f"codec must implement ForecasterCodec, got {type(codec).__name__}")
        key = (codec.model_name, codec.model_version)
        if key in self._codecs:
            raise ValueError(f"Duplicate codec registration: {key!r}")
        self._codecs[key] = codec

    @property
    def codec_keys(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._codecs)

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        return self._codecs[(model_name, model_version)]


def _build_persistence(params: Mapping[str, object]) -> Forecaster:
    unknown = set(params) - {"max_staleness_seconds"}
    if unknown:
        raise ValueError(f"Unknown parameters for persistence forecaster: {sorted(unknown)!r}")
    if "max_staleness_seconds" in params:
        return PersistenceForecaster(max_staleness_seconds=params["max_staleness_seconds"])  # type: ignore[arg-type]
    return PersistenceForecaster()


def _build_persistence_residual_quantile(params: Mapping[str, object]) -> Forecaster:
    unknown = set(params) - _PRQ_PARAM_KEYS
    if unknown:
        raise ValueError(f"Unknown parameters for persistence_residual_quantile forecaster: {sorted(unknown)!r}")
    return PersistenceResidualQuantileForecaster(**params)  # type: ignore[arg-type]


_SEASONAL_QUANTILE_PARAMS = frozenset({
    "lookback_seconds",
    "slot_window",
    "half_life_days",
    "min_samples",
    "normalize_by_active_entities",
})


def _build_seasonal_quantile(params: Mapping[str, object]) -> Forecaster:
    unknown = set(params) - _SEASONAL_QUANTILE_PARAMS
    if unknown:
        raise ValueError(f"Unknown parameters for seasonal_quantile forecaster: {sorted(unknown)!r}")
    return SeasonalQuantileForecaster(**params)  # type: ignore[arg-type]


def _build_ramp_blended_seasonal(params: Mapping[str, object]) -> Forecaster:
    unknown = set(params) - RAMP_BLENDED_SEASONAL_PARAM_KEYS
    if unknown:
        raise ValueError(f"Unknown parameters for ramp_blended_seasonal forecaster: {sorted(unknown)!r}")
    return RampBlendedSeasonalForecaster(**params)  # type: ignore[arg-type]


def _build_diurnal_ratio(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return DiurnalRatioForecaster()
    return DiurnalRatioForecaster(None, **params)


def _build_knn_trajectory_analog(params: Mapping[str, object]) -> Forecaster:
    return KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig.from_dict(params))


def default_registry() -> ForecasterRegistry:
    """Build the default registry with all built-in forecasters and codecs."""
    registry = ForecasterRegistry()
    registry.register(PersistenceForecaster().spec, _build_persistence)
    registry.register_codec(PersistenceCodec())
    registry.register(PersistenceResidualQuantileForecaster().spec, _build_persistence_residual_quantile)
    registry.register_codec(PersistenceResidualQuantileCodec())
    registry.register(SeasonalQuantileForecaster().spec, _build_seasonal_quantile)
    registry.register_codec(SeasonalQuantileCodec())
    registry.register(RampBlendedSeasonalForecaster().spec, _build_ramp_blended_seasonal)
    registry.register_codec(RampBlendedSeasonalCodec())
    registry.register(DiurnalRatioForecaster().spec, _build_diurnal_ratio)
    registry.register_codec(DiurnalRatioCodec())
    registry.register(KnnTrajectoryAnalogForecaster().spec, _build_knn_trajectory_analog)
    registry.register_codec(KnnTrajectoryAnalogCodec())
    return registry
