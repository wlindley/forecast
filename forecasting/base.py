"""Core forecasting abstract base classes, `LoadedForecaster`, and shared input guards.

User docs:
    Subclass `Forecaster` for stateless/fitted models, `TrainableForecaster`
    for unfitted blueprints, `ContextLoader` for point-in-time data providers,
    `ForecasterCodec` for versioned model serialization, and `ForecasterStore`
    for artifact persistence. Call `validate_predict_inputs` in `predict()` and
    `validate_fit_inputs` in `fit()`.

Maintainer docs:
    Depends only on stdlib, `forecast_data.models`, and `forecasting.models`.
    All interfaces use `abc.ABC` + `@abstractmethod` so both `mypy` (signatures
    and overrides) and runtime instantiation enforce the contract explicitly.
    `TrainableForecaster` intentionally does not inherit `Forecaster` so an
    unfitted blueprint cannot be passed where a prediction-ready model is required.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from forecast_data.models import INTERVAL_SECONDS, validate_5m_timestamp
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
    """Unfitted model blueprint that fits on historical context to produce a `Forecaster`."""

    @property
    @abstractmethod
    def spec(self) -> ForecasterSpec: ...

    @property
    @abstractmethod
    def train_history(self) -> HistorySpec: ...

    @abstractmethod
    def fit(
        self, training_context: ForecastContext, *, horizon_seconds: int, target_quantile: float = 0.999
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
    training_context: ForecastContext, *, horizon_seconds: int, target_quantile: float = 0.999
) -> None:
    """Validate `TrainableForecaster.fit()` arguments via `ForecastRequest` invariants."""
    if not isinstance(training_context, ForecastContext):
        raise TypeError(f"training_context must be ForecastContext, got {type(training_context).__name__}")
    ForecastRequest(origin_utc=training_context.as_of_utc, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
