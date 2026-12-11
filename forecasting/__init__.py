"""Forecasting domain interfaces, scoring, active-forecaster stores, and baselines.

User docs:
    Provides immutable domain types (`forecasting.models`), abstract base
    classes (`forecasting.base`), canonical benchmark targets & Pacific weekend
    helpers (`forecasting.canonical`), asymmetric pinball loss & trailing-window
    scoring (`forecasting.scoring`), active-forecaster schedule & forecast-log
    stores (`SqliteForecasterScheduleStore`, `InMemoryForecasterScheduleStore`,
    `SqliteForecastLogStore`, `InMemoryForecastLogStore`), point-in-time
    context loaders (`DuckDbContextLoader`, `InMemoryContextLoader`), durable
    model artifact stores (`LocalForecasterStore`, `InMemoryForecasterStore`),
    baseline forecasters (`PersistenceForecaster`), and `ForecasterRegistry`.

Maintainer docs:
    Top-level package with strict one-way dependency `forecasting -> forecast_data`.
    Core models, ABC interfaces, canonical config, scoring, in-memory stores,
    artifact stores, and baselines never import DuckDB or concrete
    `forecast_data` sources.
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
from forecasting.boundaries import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ForecastLogStore,
    IssuedForecastRecord,
    ParamValue,
    validate_forecaster_id,
)
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    CANONICAL_TIMEZONE,
    PACIFIC_ZONE,
    CanonicalSeriesTarget,
    ScheduleRuleError,
    format_pacific_iso,
    is_pacific_weekend,
    previous_pacific_saturday_utc,
    require_pacific_weekend,
)
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.forecast_log import InMemoryForecastLogStore, SqliteForecastLogStore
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
from forecasting.schedule_store import InMemoryForecasterScheduleStore, SqliteForecasterScheduleStore
from forecasting.scoring import (
    TRAILING_WINDOWS,
    EvaluatedSlot,
    ForecastInput,
    WindowScoreSummary,
    compute_trailing_windows,
    evaluate_slots,
    pinball_loss,
    summarize_window,
)
from forecasting.sqlite_schema import FORECASTING_SCHEMA_VERSION, ForecastingSchemaError

__all__ = [
    "CANONICAL_BENCHMARK_TARGETS",
    "CANONICAL_HORIZON_SECONDS",
    "CANONICAL_TARGET_QUANTILE",
    "CANONICAL_TIMEZONE",
    "FORECASTING_SCHEMA_VERSION",
    "PACIFIC_ZONE",
    "TRAILING_WINDOWS",
    "ActiveForecasterEntry",
    "ArtifactManifest",
    "ArtifactProvenance",
    "CanonicalSeriesTarget",
    "CodecLookup",
    "ContextLoader",
    "CovariatePoint",
    "DuckDbContextLoader",
    "EvaluatedSlot",
    "Forecast",
    "ForecastContext",
    "Forecaster",
    "ForecasterCodec",
    "ForecasterRegistry",
    "ForecasterScheduleStore",
    "ForecasterSpec",
    "ForecasterStore",
    "ForecastInput",
    "ForecastLogStore",
    "ForecastRequest",
    "ForecastingSchemaError",
    "HistoryPoint",
    "HistorySpec",
    "InMemoryContextLoader",
    "InMemoryForecasterScheduleStore",
    "InMemoryForecasterStore",
    "InMemoryForecastLogStore",
    "InMemorySeriesData",
    "IssuedForecastRecord",
    "LoadedForecaster",
    "LocalForecasterStore",
    "ParamValue",
    "PersistenceCodec",
    "PersistenceForecaster",
    "ScheduleRuleError",
    "SeriesHistory",
    "SeriesRef",
    "SqliteForecasterScheduleStore",
    "SqliteForecastLogStore",
    "TrainableForecaster",
    "WindowScoreSummary",
    "compute_trailing_windows",
    "default_registry",
    "evaluate_slots",
    "format_pacific_iso",
    "history_window_bounds",
    "is_pacific_weekend",
    "pinball_loss",
    "previous_pacific_saturday_utc",
    "require_aligned_span",
    "require_pacific_weekend",
    "summarize_window",
    "validate_artifact_id",
    "validate_fit_inputs",
    "validate_forecaster_id",
    "validate_predict_inputs",
]
