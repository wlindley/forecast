"""Baseline forecaster implementations (`PersistenceForecaster`, `RampBlendedSeasonalForecaster`, and codecs).

User docs:
    Import `PersistenceForecaster`, `PersistenceCodec`,
    `RampBlendedSeasonalForecaster`, and `RampBlendedSeasonalCodec` from
    `forecasting.baselines` (or via `forecasting`) for reference baseline models.

Maintainer docs:
    Thin facade re-exporting concrete baseline implementations under
    `forecasting.baselines`.
"""
from __future__ import annotations

from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalCodec, RampBlendedSeasonalForecaster

__all__ = [
    "PersistenceCodec",
    "PersistenceForecaster",
    "RampBlendedSeasonalCodec",
    "RampBlendedSeasonalForecaster",
]
