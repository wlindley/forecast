"""Forecasting domain interfaces, point-in-time loaders, persistence, and baselines.

User docs:
    Provides immutable domain types (`forecasting.models`), abstract base
    classes (`forecasting.base`), point-in-time context loaders
    (`DuckDbContextLoader`, `InMemoryContextLoader`), durable model artifact
    stores (`LocalForecasterStore`, `InMemoryForecasterStore`), baseline
    forecasters (`PersistenceForecaster`), and `ForecasterRegistry`.

Maintainer docs:
    Top-level package with strict one-way dependency `forecasting -> forecast_data`.
    Core models, ABC interfaces, in-memory loader, artifact stores, and baselines
    never import DuckDB, SQLite, or concrete `forecast_data` sources.
"""
from __future__ import annotations

from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import (
    CodecLookup,
    ContextLoader,
    Forecaster,
    ForecasterCodec,
    ForecasterStore,
    LoadedForecaster,
    TrainableForecaster,
    history_window_bounds,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    CovariatePoint,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
    require_aligned_span,
    validate_artifact_id,
)
from forecasting.registry import ForecasterRegistry, default_registry

__all__ = [
    "ArtifactManifest",
    "ArtifactProvenance",
    "CodecLookup",
    "ContextLoader",
    "CovariatePoint",
    "DuckDbContextLoader",
    "Forecast",
    "ForecastContext",
    "Forecaster",
    "ForecasterCodec",
    "ForecasterRegistry",
    "ForecasterSpec",
    "ForecasterStore",
    "ForecastRequest",
    "HistoryPoint",
    "HistorySpec",
    "InMemoryContextLoader",
    "InMemoryForecasterStore",
    "InMemorySeriesData",
    "LoadedForecaster",
    "LocalForecasterStore",
    "PersistenceCodec",
    "PersistenceForecaster",
    "SeriesHistory",
    "SeriesRef",
    "TrainableForecaster",
    "default_registry",
    "history_window_bounds",
    "require_aligned_span",
    "validate_artifact_id",
    "validate_fit_inputs",
    "validate_predict_inputs",
]
