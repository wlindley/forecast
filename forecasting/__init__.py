"""Forecasting domain interfaces, scoring, active-forecaster stores, and baselines.

User docs:
    Provides immutable domain types (`forecasting.models`), abstract base
    classes (`forecasting.base`), canonical benchmark targets & Pacific weekend
    helpers (`forecasting.canonical`), asymmetric pinball loss & trailing-window
    scoring (`forecasting.scoring`), active-forecaster schedule & forecast-log
    stores (`SqliteForecasterScheduleStore`, `InMemoryForecasterScheduleStore`,
    `SqliteForecastLogStore`, `InMemoryForecastLogStore`), active-forecaster
    runner & leak-free backfill (`ActiveForecasterService`, `ForecasterResolver`,
    `IssueRunSummary`, `switch_active_forecaster`), `active_model` status
    snapshot builder (`build_active_model_snapshot`), point-in-time
    context loaders (`DuckDbContextLoader`, `InMemoryContextLoader`), durable
    model artifact stores (`LocalForecasterStore`, `InMemoryForecasterStore`),
    baseline forecasters (`PersistenceForecaster`,
    `PersistenceResidualQuantileForecaster`, `SeasonalQuantileForecaster`,
    `RampBlendedSeasonalForecaster`, `DiurnalRatioForecaster`,
    `KnnTrajectoryAnalogForecaster`), and `ForecasterRegistry`.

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
from forecasting.baselines.diurnal_ratio import (
    DiurnalRatioCodec,
    DiurnalRatioConfig,
    DiurnalRatioForecaster,
)
from forecasting.baselines.knn_trajectory_analog import (
    KnnTrajectoryAnalogCodec,
    KnnTrajectoryAnalogConfig,
    KnnTrajectoryAnalogForecaster,
)
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import (
    PersistenceResidualQuantileCodec,
    PersistenceResidualQuantileForecaster,
)
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalCodec, RampBlendedSeasonalForecaster
from forecasting.baselines.seasonal_quantile import SeasonalQuantileCodec, SeasonalQuantileForecaster
from forecasting.boundaries import (
    CANDIDATE_REGISTRY_FILENAME,
    CANDIDATE_REGISTRY_SCHEMA_VERSION,
    CANDIDATE_RUN_MODES,
    ActiveForecasterEntry,
    CandidateIdentityKey,
    CandidateRecord,
    CandidateRegistry,
    CandidateRegistryStore,
    CandidateSeriesScore,
    ForecasterScheduleStore,
    ForecastLogStore,
    IssuedForecastRecord,
    ParamValue,
    derive_artifact_bucket_uri,
    normalize_params,
    validate_forecaster_id,
    validate_gcs_uri,
)
from forecasting.candidate_store import GcsCandidateRegistryStore, InMemoryCandidateRegistryStore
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
from forecasting.promotion import (
    CandidateEvaluation,
    PromotionDecision,
    PromotionOutcome,
    PromotionPolicy,
    evaluate_candidates,
    promote_best_forecaster,
    sync_artifact_from_gcs,
)
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.runner import (
    ActiveForecasterService,
    ForecasterResolver,
    IssueRunSummary,
    switch_active_forecaster,
)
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
from forecasting.snapshot import (
    ACTIVE_MODEL_FRESHNESS_SECONDS,
    ACTIVE_MODEL_SCHEMA_VERSION,
    ACTIVE_MODEL_SECTION_ID,
    MAX_EXCEEDANCE_MARKERS,
    build_active_model_snapshot,
)
from forecasting.sqlite_schema import FORECASTING_SCHEMA_VERSION, ForecastingSchemaError

__all__ = [
    "ACTIVE_MODEL_FRESHNESS_SECONDS",
    "ACTIVE_MODEL_SCHEMA_VERSION",
    "ACTIVE_MODEL_SECTION_ID",
    "CANDIDATE_REGISTRY_FILENAME",
    "CANDIDATE_REGISTRY_SCHEMA_VERSION",
    "CANDIDATE_RUN_MODES",
    "CANONICAL_BENCHMARK_TARGETS",
    "CANONICAL_HORIZON_SECONDS",
    "CANONICAL_TARGET_QUANTILE",
    "CANONICAL_TIMEZONE",
    "FORECASTING_SCHEMA_VERSION",
    "MAX_EXCEEDANCE_MARKERS",
    "PACIFIC_ZONE",
    "TRAILING_WINDOWS",
    "ActiveForecasterEntry",
    "ActiveForecasterService",
    "ArtifactManifest",
    "ArtifactProvenance",
    "CandidateEvaluation",
    "CandidateIdentityKey",
    "CandidateRecord",
    "CandidateRegistry",
    "CandidateRegistryStore",
    "CandidateSeriesScore",
    "CanonicalSeriesTarget",
    "CodecLookup",
    "ContextLoader",
    "CovariatePoint",
    "DiurnalRatioCodec",
    "DiurnalRatioConfig",
    "DiurnalRatioForecaster",
    "DuckDbContextLoader",
    "EvaluatedSlot",
    "Forecast",
    "ForecastContext",
    "Forecaster",
    "ForecasterCodec",
    "ForecasterRegistry",
    "ForecasterResolver",
    "ForecasterScheduleStore",
    "ForecasterSpec",
    "ForecasterStore",
    "ForecastInput",
    "ForecastLogStore",
    "ForecastRequest",
    "ForecastingSchemaError",
    "GcsCandidateRegistryStore",
    "HistoryPoint",
    "HistorySpec",
    "InMemoryCandidateRegistryStore",
    "InMemoryContextLoader",
    "InMemoryForecasterScheduleStore",
    "InMemoryForecasterStore",
    "InMemoryForecastLogStore",
    "InMemorySeriesData",
    "IssueRunSummary",
    "IssuedForecastRecord",
    "KnnTrajectoryAnalogCodec",
    "KnnTrajectoryAnalogConfig",
    "KnnTrajectoryAnalogForecaster",
    "LoadedForecaster",
    "LocalForecasterStore",
    "ParamValue",
    "PersistenceCodec",
    "PersistenceForecaster",
    "PersistenceResidualQuantileCodec",
    "PersistenceResidualQuantileForecaster",
    "PromotionDecision",
    "PromotionOutcome",
    "PromotionPolicy",
    "RampBlendedSeasonalCodec",
    "RampBlendedSeasonalForecaster",
    "ScheduleRuleError",
    "SeasonalQuantileCodec",
    "SeasonalQuantileForecaster",
    "SeriesHistory",
    "SeriesRef",
    "SqliteForecasterScheduleStore",
    "SqliteForecastLogStore",
    "TrainableForecaster",
    "WindowScoreSummary",
    "build_active_model_snapshot",
    "compute_trailing_windows",
    "default_registry",
    "derive_artifact_bucket_uri",
    "evaluate_candidates",
    "evaluate_slots",
    "format_pacific_iso",
    "history_window_bounds",
    "is_pacific_weekend",
    "normalize_params",
    "pinball_loss",
    "previous_pacific_saturday_utc",
    "promote_best_forecaster",
    "require_aligned_span",
    "require_pacific_weekend",
    "summarize_window",
    "switch_active_forecaster",
    "sync_artifact_from_gcs",
    "validate_artifact_id",
    "validate_fit_inputs",
    "validate_forecaster_id",
    "validate_gcs_uri",
    "validate_predict_inputs",
]
