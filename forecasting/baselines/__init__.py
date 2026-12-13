"""Baseline forecaster implementations (`PersistenceForecaster`, `PersistenceResidualQuantileForecaster`, `SeasonalQuantileForecaster`, `RampBlendedSeasonalForecaster`, `DiurnalRatioForecaster`, `KnnTrajectoryAnalogForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `PersistenceResidualQuantileForecaster`, `PersistenceResidualQuantileCodec`,
    `SeasonalQuantileForecaster`, `SeasonalQuantileCodec`,
    `RampBlendedSeasonalForecaster`, `RampBlendedSeasonalCodec`,
    `DiurnalRatioConfig`, `DiurnalRatioForecaster`, `DiurnalRatioCodec`,
    `KnnTrajectoryAnalogConfig`, `KnnTrajectoryAnalogForecaster`, and
    `KnnTrajectoryAnalogCodec` from `forecasting.baselines` (or via
    `forecasting`) for reference baseline models.

Maintainer docs:
    Thin facade re-exporting concrete baseline implementations under
    `forecasting.baselines`.
"""
from __future__ import annotations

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

__all__ = [
    "DiurnalRatioCodec",
    "DiurnalRatioConfig",
    "DiurnalRatioForecaster",
    "KnnTrajectoryAnalogCodec",
    "KnnTrajectoryAnalogConfig",
    "KnnTrajectoryAnalogForecaster",
    "PersistenceCodec",
    "PersistenceForecaster",
    "PersistenceResidualQuantileCodec",
    "PersistenceResidualQuantileForecaster",
    "RampBlendedSeasonalCodec",
    "RampBlendedSeasonalForecaster",
    "SeasonalQuantileCodec",
    "SeasonalQuantileForecaster",
]
