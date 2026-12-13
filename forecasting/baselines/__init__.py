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
