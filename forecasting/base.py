"""Core forecasting protocols, `LoadedForecaster`, and shared input guards.

User docs:
    Implement `Forecaster` for stateless/fitted models, `TrainableForecaster`
    for unfitted blueprints, `ContextLoader` for point-in-time data providers,
    `ForecasterCodec` for versioned model serialization, and `ForecasterStore`
    for artifact persistence. Call `validate_predict_inputs` in `predict()` and
    `validate_fit_inputs` in `fit()`.

Maintainer docs:
    Depends only on stdlib, `forecast_data.models`, and `forecasting.models`.
    `TrainableForecaster` intentionally does not inherit `Forecaster` so an
    unfitted blueprint cannot be passed where a prediction-ready model is required.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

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


@runtime_checkable
class Forecaster(Protocol):
    """Stateless or already-fitted single-series point/quantile forecaster."""

    @property
    def spec(self) -> ForecasterSpec: ...

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None: ...


@runtime_checkable
class TrainableForecaster(Protocol):
    """Unfitted model blueprint that fits on historical context to produce a `Forecaster`."""

    @property
    def spec(self) -> ForecasterSpec: ...

    @property
    def train_history(self) -> HistorySpec: ...

    def fit(
        self, training_context: ForecastContext, *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster: ...


@runtime_checkable
class ContextLoader(Protocol):
    """Point-in-time read-only data provider for forecasters, backtests, and runners."""

    def resolve_series(self, ref: SeriesRef) -> SeriesRef: ...

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]: ...

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext: ...

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None: ...


@runtime_checkable
class ForecasterCodec(Protocol):
    """Versioned byte serializer/deserializer for one `(model_name, model_version)` (never pickle)."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def format_version(self) -> str: ...

    def serialize(self, forecaster: Forecaster) -> bytes: ...

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Forecaster: ...


@runtime_checkable
class CodecLookup(Protocol):
    """Read-only lookup of registered `ForecasterCodec`s (satisfied by `ForecasterRegistry`)."""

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


@runtime_checkable
class ForecasterStore(Protocol):
    """Durable or in-memory persistence boundary for fitted `Forecaster` artifacts."""

    def save(
        self, forecaster: Forecaster, provenance: ArtifactProvenance, *, overwrite: bool = False
    ) -> ArtifactManifest: ...

    def load(self, artifact_id: str) -> LoadedForecaster: ...

    def get_manifest(self, artifact_id: str) -> ArtifactManifest: ...

    def list_manifests(
        self,
        *,
        series: SeriesRef | None = None,
        model_name: str | None = None,
        horizon_seconds: int | None = None,
        trained_as_of_max_utc: int | None = None,
    ) -> tuple[ArtifactManifest, ...]: ...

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
