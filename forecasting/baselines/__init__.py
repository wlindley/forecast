"""Baseline forecaster implementations (`PersistenceForecaster`, `PersistenceResidualQuantileForecaster`, `SeasonalQuantileForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `PersistenceResidualQuantileForecaster`, `PersistenceResidualQuantileCodec`,
    `SeasonalQuantileForecaster`, and `SeasonalQuantileCodec` from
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
from forecasting.baselines.seasonal_quantile import SeasonalQuantileCodec, SeasonalQuantileForecaster

__all__ = [
    "PersistenceCodec",
    "PersistenceForecaster",
    "PersistenceResidualQuantileCodec",
    "PersistenceResidualQuantileForecaster",
    "SeasonalQuantileCodec",
    "SeasonalQuantileForecaster",
]
