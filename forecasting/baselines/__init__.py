"""Baseline forecaster implementations (`PersistenceForecaster`, `PersistenceResidualQuantileForecaster`, `SeasonalQuantileForecaster`, `RampBlendedSeasonalForecaster`, `DiurnalRatioForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `PersistenceResidualQuantileForecaster`, `PersistenceResidualQuantileCodec`,
    `SeasonalQuantileForecaster`, `SeasonalQuantileCodec`,
    `RampBlendedSeasonalForecaster`, `RampBlendedSeasonalCodec`,
    `DiurnalRatioConfig`, `DiurnalRatioForecaster`, and `DiurnalRatioCodec` from
    `forecasting.baselines` (or via `forecasting`) for reference baseline models.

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
    "PersistenceCodec",
    "PersistenceForecaster",
    "PersistenceResidualQuantileCodec",
    "PersistenceResidualQuantileForecaster",
    "RampBlendedSeasonalCodec",
    "RampBlendedSeasonalForecaster",
    "SeasonalQuantileCodec",
    "SeasonalQuantileForecaster",
]
