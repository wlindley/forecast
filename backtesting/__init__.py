"""Backtesting experiment specifications and leak-free walk-forward splitter.

User docs:
    Import validated experiment specs (`RunMode`, `ModelKind`,
    `ModelCandidateSpec`, `CalendarFilter`, `HistorySubset`,
    `WalkForwardPolicy`, `StressConfig`, `MonteCarloSpec`, `ExperimentSpec`,
    `load_experiment_spec`) and walk-forward fold splitting (`BacktestFold`,
    `build_folds`) directly from `backtesting`.

Maintainer docs:
    Top-level package with strict one-way DAG:
        `forecast_common` / `forecast_data` / `forecasting`
          -> `backtesting.specs`
          -> `backtesting.splitter`
          -> `backtesting` (public facade)
"""
from __future__ import annotations

from backtesting.specs import (
    PACIFIC_TZ_NAME,
    CalendarFilter,
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    StressConfig,
    WalkForwardPolicy,
    load_experiment_spec,
)
from backtesting.splitter import BacktestFold, build_folds

__all__ = [
    "PACIFIC_TZ_NAME",
    "BacktestFold",
    "CalendarFilter",
    "ExperimentSpec",
    "HistorySubset",
    "ModelCandidateSpec",
    "ModelKind",
    "MonteCarloSpec",
    "RunMode",
    "StressConfig",
    "WalkForwardPolicy",
    "build_folds",
    "load_experiment_spec",
]
