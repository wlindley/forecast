"""Baseline forecaster implementations (`PersistenceForecaster`, `PersistenceResidualQuantileForecaster`, `SeasonalQuantileForecaster`, `RampBlendedSeasonalForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `PersistenceResidualQuantileForecaster`, `PersistenceResidualQuantileCodec`,
    `SeasonalQuantileForecaster`, `SeasonalQuantileCodec`,
    `RampBlendedSeasonalForecaster`, and `RampBlendedSeasonalCodec` from
    `forecasting.baselines` (or via `forecasting`) for reference baseline models.

Maintainer docs:
    Thin facade re-exporting concrete baseline implementations under
    `forecasting.baselines`.
"""
from __future__ import annotations

from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import (
    PersistenceResidualQuantileCodec,
    PersistenceResidualQuantileForecaster,
)
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalCodec, RampBlendedSeasonalForecaster
from forecasting.baselines.seasonal_quantile import SeasonalQuantileCodec, SeasonalQuantileForecaster

__all__ = [
    "PersistenceCodec",
    "PersistenceForecaster",
    "PersistenceResidualQuantileCodec",
    "PersistenceResidualQuantileForecaster",
    "RampBlendedSeasonalCodec",
    "RampBlendedSeasonalForecaster",
    "SeasonalQuantileCodec",
    "SeasonalQuantileForecaster",
]
