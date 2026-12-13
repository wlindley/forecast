"""Backtesting experiment specs, splitting, staging, checkpoints, Monte Carlo, metrics, engine, runner, and snapshots.

User docs:
    Import validated experiment specifications (`ExperimentSpec`, `RunMode`,
    `ModelKind`, `ModelCandidateSpec`, `CalendarFilter`, `HistorySubset`,
    `WalkForwardPolicy`, `StressConfig`, `MonteCarloSpec`,
    `load_experiment_spec`), walk-forward splitting (`BacktestFold`,
    `build_folds`), bounded DuckDB staging (`StagingConfig`, `StagedWindow`,
    `open_bounded_duckdb_loader`, `stage_window_from_loader`,
    `iter_staged_chunks`, `compute_top_peak_days_pacific`), resumable
    checkpoints and locks (`CheckpointStore`, `SqliteCheckpointStore`,
    `InMemoryCheckpointStore`, `RunLock`, `BacktestLockError`,
    `CheckpointMismatchError`), Monte Carlo generators
    (`SyntheticSeriesGenerator`, `MstlBlockBootstrapGenerator`,
    `EmpiricalCopulaGenerator`, `SyntheticGeneratorRegistry`,
    `default_generator_registry`), scoring (`BacktestEvaluationSummary`,
    `MetricRegistry`, `default_metric_registry`, `summarize_backtest_slots`,
    `aggregate_trial_summaries`), execution (`BacktestRunner`,
    `BacktestRunResult`, `compute_spec_sha256`), canonical candidate extraction
    and publishing (`CandidatePublishSummary`, `extract_canonical_candidates`,
    `publish_candidates`), and status-page snapshots
    (`build_models_snapshot`, `write_models_snapshot`) directly from
    `backtesting`.

Maintainer docs:
    Public facade for `backtesting` following a strict one-way DAG:
        `forecast_common` / `forecast_data` / `forecasting`
          -> `specs`, `checkpoint`, `metrics`
          -> `splitter`, `staging`, `monte_carlo`
          -> `engine`
          -> `runner`
          -> `snapshot`
          -> `backtesting` (public facade; excludes thin CLI entrypoints)
"""
from __future__ import annotations

from backtesting.candidates import (
    CandidatePublishSummary,
    extract_canonical_candidates,
    publish_candidates,
)
from backtesting.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    BacktestLockError,
    CheckpointMismatchError,
    CheckpointStore,
    CompletedWorkUnit,
    InMemoryCheckpointStore,
    RunLock,
    SqliteCheckpointStore,
    WorkUnitKey,
)
from backtesting.engine import (
    BacktestRunResult,
    FoldCompleteCallback,
    FoldResult,
    FoldUnitRecord,
    SavedArtifactRecord,
    SeriesModelResult,
    TrialCompleteCallback,
    TrialUnitRecord,
    build_artifact_id,
    fit_and_save_final_model,
    fit_calibration_distribution,
    merge_evaluation_summaries,
    run_monte_carlo_candidate,
    run_walk_forward_candidate,
    run_walk_forward_joint_trainable,
)
from backtesting.metrics import (
    BacktestEvaluationSummary,
    ComputeCost,
    MetricQuantiles,
    MetricRegistry,
    ScoringMetric,
    TrialDistributionSummary,
    aggregate_trial_summaries,
    default_metric_registry,
    summarize_backtest_slots,
)
from backtesting.monte_carlo import (
    DAILY_STEPS,
    DEFAULT_AR_ORDER,
    MAX_BLOCK_LENGTH,
    MIN_BLOCK_LENGTH,
    MIN_CALIBRATION_VALID_POINTS,
    WEEKLY_STEPS,
    EmpiricalCopulaGenerator,
    FittedSeriesDistribution,
    MstlBlockBootstrapGenerator,
    SyntheticGeneratorRegistry,
    SyntheticSeriesGenerator,
    apply_stress,
    default_generator_registry,
)
from backtesting.runner import (
    PREDICTION_CSV_COLUMNS,
    BacktestRunner,
    compute_spec_sha256,
)
from backtesting.snapshot import (
    MAX_DETAIL_POINTS,
    MAX_EXCEEDANCE_MARKERS,
    MAX_RECENT_RUNS,
    MODELS_CATEGORY,
    MODELS_FRESHNESS_SECONDS,
    MODELS_SCHEMA_VERSION,
    MODELS_SECTION_ID,
    MODELS_TITLE,
    build_models_snapshot,
    write_models_snapshot,
)
from backtesting.specs import (
    PACIFIC_TZ_NAME,
    CalendarFilter,
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    ParamScalar,
    ParamValue,
    RunMode,
    StressConfig,
    WalkForwardPolicy,
    WindowType,
    load_experiment_spec,
)
from backtesting.splitter import BacktestFold, build_folds
from backtesting.staging import (
    StagedWindow,
    StagingConfig,
    compute_top_peak_days_pacific,
    iter_staged_chunks,
    open_bounded_duckdb_loader,
    stage_window_from_loader,
)

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DAILY_STEPS",
    "DEFAULT_AR_ORDER",
    "MAX_BLOCK_LENGTH",
    "MAX_DETAIL_POINTS",
    "MAX_EXCEEDANCE_MARKERS",
    "MAX_RECENT_RUNS",
    "MIN_BLOCK_LENGTH",
    "MIN_CALIBRATION_VALID_POINTS",
    "MODELS_CATEGORY",
    "MODELS_FRESHNESS_SECONDS",
    "MODELS_SCHEMA_VERSION",
    "MODELS_SECTION_ID",
    "MODELS_TITLE",
    "PACIFIC_TZ_NAME",
    "PREDICTION_CSV_COLUMNS",
    "WEEKLY_STEPS",
    "BacktestEvaluationSummary",
    "BacktestFold",
    "BacktestLockError",
    "BacktestRunResult",
    "BacktestRunner",
    "CalendarFilter",
    "CandidatePublishSummary",
    "CheckpointMismatchError",
    "CheckpointStore",
    "CompletedWorkUnit",
    "ComputeCost",
    "EmpiricalCopulaGenerator",
    "ExperimentSpec",
    "FittedSeriesDistribution",
    "FoldCompleteCallback",
    "FoldResult",
    "FoldUnitRecord",
    "HistorySubset",
    "InMemoryCheckpointStore",
    "MetricQuantiles",
    "MetricRegistry",
    "ModelCandidateSpec",
    "ModelKind",
    "MonteCarloSpec",
    "MstlBlockBootstrapGenerator",
    "ParamScalar",
    "ParamValue",
    "RunLock",
    "RunMode",
    "SavedArtifactRecord",
    "ScoringMetric",
    "SeriesModelResult",
    "SqliteCheckpointStore",
    "StagedWindow",
    "StagingConfig",
    "StressConfig",
    "SyntheticGeneratorRegistry",
    "SyntheticSeriesGenerator",
    "TrialCompleteCallback",
    "TrialDistributionSummary",
    "TrialUnitRecord",
    "WalkForwardPolicy",
    "WindowType",
    "WorkUnitKey",
    "aggregate_trial_summaries",
    "apply_stress",
    "build_artifact_id",
    "build_folds",
    "build_models_snapshot",
    "compute_spec_sha256",
    "compute_top_peak_days_pacific",
    "default_generator_registry",
    "default_metric_registry",
    "extract_canonical_candidates",
    "fit_and_save_final_model",
    "fit_calibration_distribution",
    "iter_staged_chunks",
    "load_experiment_spec",
    "merge_evaluation_summaries",
    "open_bounded_duckdb_loader",
    "publish_candidates",
    "run_monte_carlo_candidate",
    "run_walk_forward_candidate",
    "run_walk_forward_joint_trainable",
    "stage_window_from_loader",
    "summarize_backtest_slots",
    "write_models_snapshot",
]
