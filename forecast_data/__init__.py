"""Electrical load data pipeline, storage, backup, and exploration package.

User docs:
    Downstream packages import canonical 5-minute UTC domain primitives
    (`INTERVAL_SECONDS`, `SourceSpec`, timestamp and identifier validators),
    default built-in source specs (`default_source_specs`), and Parquet/DuckDB
    storage (`DuckDbParquetStore`) from this public facade. See
    `forecast_data/README.md` for CLI usage and CC BY 4.0 attribution.

Maintainer docs:
    Modules follow a strict one-way DAG rooted at `models` and `boundaries`.
    This facade imports only `models`, `sources.registry`, and
    `storage.duckdb_store` (never `cli`, `ingest`, `analytics`, or `web`) so
    the package DAG remains acyclic.
"""
from __future__ import annotations

from forecast_data.models import (
    INTERVAL_SECONDS,
    SourceSpec,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)
from forecast_data.sources.registry import default_source_specs
from forecast_data.storage.duckdb_store import DuckDbParquetStore

__all__ = [
    "DuckDbParquetStore",
    "INTERVAL_SECONDS",
    "SourceSpec",
    "default_source_specs",
    "validate_5m_timestamp",
    "validate_identifier",
    "validate_source_id",
]
