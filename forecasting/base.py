"""Core forecasting abstract base classes, `LoadedForecaster`, and shared input guards.

User docs:
    Subclass `Forecaster` for stateless/fitted models, `TrainableForecaster`
    for unfitted blueprints, `ContextLoader` for point-in-time data providers,
    `ForecasterCodec` for versioned model serialization, and `ForecasterStore`
    for artifact persistence. Call `validate_predict_inputs` in `predict()` and
    `validate_fit_inputs` in `fit()`.

Maintainer docs:
    Depends only on stdlib, `forecast_data`, and `forecasting.models`.
    All interfaces use `abc.ABC` + `@abstractmethod` so both `mypy` (signatures
    and overrides) and runtime instantiation enforce the contract explicitly.
    `TrainableForecaster` intentionally does not inherit `Forecaster` so an
    unfitted blueprint cannot be passed where a prediction-ready model is required.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesRef,
)


class Forecaster(ABC):
    """Stateless or already-fitted single-series point/quantile forecaster."""

    @property
    @abstractmethod
    def spec(self) -> ForecasterSpec: ...

    @abstractmethod
    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None: ...


class TrainableForecaster(ABC):
    """Unfitted model blueprint that fits on one or more series contexts to produce one `Forecaster`."""

    @property
    @abstractmethod
    def spec(self) -> ForecasterSpec: ...

    @property
    @abstractmethod
    def train_history(self) -> HistorySpec: ...

    @abstractmethod
    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster: ...


class ContextLoader(ABC):
    """Point-in-time read-only data provider for forecasters, backtests, and runners."""

    @abstractmethod
    def resolve_series(self, ref: SeriesRef) -> SeriesRef: ...

    @abstractmethod
    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]: ...

    @abstractmethod
    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext: ...

    @abstractmethod
    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None: ...


class ForecasterCodec(ABC):
    """Versioned byte serializer/deserializer for one `(model_name, model_version)` (never pickle)."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def model_version(self) -> str: ...

    @property
    @abstractmethod
    def format_version(self) -> str: ...

    @abstractmethod
    def serialize(self, forecaster: Forecaster) -> bytes: ...

    @abstractmethod
    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Forecaster: ...


class CodecLookup(ABC):
    """Read-only lookup of registered `ForecasterCodec`s (implemented by `ForecasterRegistry`)."""

    @abstractmethod
    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec: ...


@dataclass(frozen=True)
class LoadedForecaster:
    """Immutable pair of a verified deserialized `Forecaster` and its `ArtifactManifest`."""

    forecaster: Forecaster
    manifest: ArtifactManifest

    def __post_init__(self) -> None:
        if not isinstance(self.forecaster, Forecaster):
            raise TypeError(f"forecaster must implement Forecaster, got {type(self.forecaster).__name__}")
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError(f"manifest must be ArtifactManifest, got {type(self.manifest).__name__}")


class ForecasterStore(ABC):
    """Durable or in-memory persistence boundary for fitted `Forecaster` artifacts."""

    @abstractmethod
    def save(
        self, forecaster: Forecaster, provenance: ArtifactProvenance, *, overwrite: bool = False
    ) -> ArtifactManifest: ...

    @abstractmethod
    def load(self, artifact_id: str) -> LoadedForecaster: ...

    @abstractmethod
    def get_manifest(self, artifact_id: str) -> ArtifactManifest: ...

    @abstractmethod
    def list_manifests(
        self,
        *,
        series: SeriesRef | None = None,
        model_name: str | None = None,
        horizon_seconds: int | None = None,
        trained_as_of_max_utc: int | None = None,
    ) -> tuple[ArtifactManifest, ...]: ...

    @abstractmethod
    def delete(self, artifact_id: str) -> None: ...


def history_window_bounds(as_of_utc: int, lookback_seconds: int) -> tuple[int, int]:
    """Return half-open `[start_utc, end_utc)` strictly clamped to `ts <= as_of_utc`."""
    validate_5m_timestamp(as_of_utc)
    # Reuse HistorySpec validation so lookback rules stay single-source-of-truth.
    HistorySpec(lookback_seconds=lookback_seconds)
    end_utc = as_of_utc + INTERVAL_SECONDS
    if lookback_seconds == 0:
        return (end_utc, end_utc)
    return (max(0, end_utc - lookback_seconds), end_utc)


def validate_predict_inputs(context: ForecastContext, request: ForecastRequest) -> None:
    """Enforce input types and zero lookahead (`context.as_of_utc <= request.origin_utc`)."""
    if not isinstance(context, ForecastContext):
        raise TypeError(f"context must be ForecastContext, got {type(context).__name__}")
    if not isinstance(request, ForecastRequest):
        raise TypeError(f"request must be ForecastRequest, got {type(request).__name__}")
    if context.as_of_utc > request.origin_utc:
        raise ValueError(
            f"Lookahead violation: context.as_of_utc ({context.as_of_utc}) > request.origin_utc ({request.origin_utc})"
        )


def validate_fit_inputs(
    training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
) -> tuple[ForecastContext, ...]:
    """Validate multi-series `TrainableForecaster.fit()` arguments and return an immutable tuple."""
    if isinstance(training_contexts, (str, bytes)) or not isinstance(training_contexts, Sequence):
        raise TypeError(
            f"training_contexts must be a Sequence[ForecastContext], got {type(training_contexts).__name__}"
        )
    if not training_contexts:
        raise ValueError("training_contexts must be non-empty")
    validated: list[ForecastContext] = []
    seen_series: set[SeriesRef] = set()
    as_of_utc: int | None = None
    for ctx in training_contexts:
        if not isinstance(ctx, ForecastContext):
            raise TypeError(f"training_contexts elements must be ForecastContext, got {type(ctx).__name__}")
        if ctx.series in seen_series:
            raise ValueError(f"Duplicate series in training_contexts: {ctx.series.canonical_id!r}")
        if as_of_utc is None:
            as_of_utc = ctx.as_of_utc
        elif ctx.as_of_utc != as_of_utc:
            raise ValueError(f"All training_contexts must share as_of_utc: got {as_of_utc} and {ctx.as_of_utc}")
        seen_series.add(ctx.series)
        validated.append(ctx)
    assert as_of_utc is not None
    ForecastRequest(origin_utc=as_of_utc, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
    return tuple(validated)


ForecasterFactory = Callable[[Mapping[str, object]], Forecaster]
TrainableForecasterFactory = Callable[[Mapping[str, object]], TrainableForecaster]


def _validate_registration_fields(spec: object, factory: object, codecs: object) -> None:
    if not isinstance(spec, ForecasterSpec):
        raise TypeError(f"spec must be ForecasterSpec, got {type(spec).__name__}")
    if not callable(factory):
        raise TypeError(f"factory must be callable, got {type(factory).__name__}")
    if not isinstance(codecs, tuple) or not all(isinstance(c, ForecasterCodec) for c in codecs):
        raise TypeError("codecs must be a tuple of ForecasterCodec instances")


@dataclass(frozen=True)
class DirectForecasterRegistration:
    """Declarative bundle registering a direct `Forecaster` factory and its codec(s)."""

    spec: ForecasterSpec
    factory: ForecasterFactory
    codecs: tuple[ForecasterCodec, ...] = ()

    def __post_init__(self) -> None:
        _validate_registration_fields(self.spec, self.factory, self.codecs)


@dataclass(frozen=True)
class TrainableForecasterRegistration:
    """Declarative bundle registering a `TrainableForecaster` factory and its codec(s)."""

    spec: ForecasterSpec
    factory: TrainableForecasterFactory
    codecs: tuple[ForecasterCodec, ...] = ()

    def __post_init__(self) -> None:
        _validate_registration_fields(self.spec, self.factory, self.codecs)


ForecasterRegistration = DirectForecasterRegistration | TrainableForecasterRegistration


def validate_param_keys(params: Mapping[str, object], allowed: frozenset[str], model_name: str) -> None:
    """Reject non-mapping `params` or keys outside `allowed` for a forecaster factory."""
    if not isinstance(params, Mapping):
        raise TypeError(f"params must be a Mapping, got {type(params).__name__}")
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for {model_name} forecaster: {sorted(unknown)!r}")
