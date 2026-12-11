"""Baseline forecaster implementations (`PersistenceForecaster` and codecs).

User docs:
    Import `PersistenceForecaster` and `PersistenceCodec` from
    `forecasting.baselines` (or via `forecasting`) for reference baseline models.

Maintainer docs:
    Thin facade re-exporting concrete baseline implementations under
    `forecasting.baselines`.
"""
from __future__ import annotations

from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster

__all__ = ["PersistenceCodec", "PersistenceForecaster"]
