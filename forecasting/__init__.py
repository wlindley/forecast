"""Forecasting domain interfaces, point-in-time loaders, persistence, and baselines.

User docs:
    Provides immutable domain types (`forecasting.models`), runtime-checkable
    protocols (`forecasting.base`), point-in-time context loaders
    (`DuckDbContextLoader`, `InMemoryContextLoader`), durable model artifact
    stores (`LocalForecasterStore`, `InMemoryForecasterStore`), baseline
    forecasters (`PersistenceForecaster`), and `ForecasterRegistry`.

Maintainer docs:
    Top-level package with strict one-way dependency `forecasting -> forecast_data`.
    Core models, protocols, in-memory loader, artifact stores, and baselines
    never import DuckDB, SQLite, or concrete `forecast_data` sources.
"""
from __future__ import annotations
