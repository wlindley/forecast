"""Baseline forecaster implementations (`PersistenceForecaster`, `KnnTrajectoryAnalogForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `KnnTrajectoryAnalogConfig`, `KnnTrajectoryAnalogForecaster`, and
    `KnnTrajectoryAnalogCodec` from `forecasting.baselines` (or via
    `forecasting`) for reference baseline models.

Maintainer docs:
    Thin facade re-exporting concrete baseline implementations under
    `forecasting.baselines`.
"""
from __future__ import annotations

from forecasting.baselines.knn_trajectory_analog import (
    KnnTrajectoryAnalogCodec,
    KnnTrajectoryAnalogConfig,
    KnnTrajectoryAnalogForecaster,
)
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster

__all__ = [
    "KnnTrajectoryAnalogCodec",
    "KnnTrajectoryAnalogConfig",
    "KnnTrajectoryAnalogForecaster",
    "PersistenceCodec",
    "PersistenceForecaster",
]
