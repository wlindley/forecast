"""Baseline forecaster implementations (`PersistenceForecaster`, `DiurnalRatioForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`, `DiurnalRatioConfig`,
    `DiurnalRatioForecaster`, and `DiurnalRatioCodec` from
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

__all__ = [
    "DiurnalRatioCodec",
    "DiurnalRatioConfig",
    "DiurnalRatioForecaster",
    "PersistenceCodec",
    "PersistenceForecaster",
]
