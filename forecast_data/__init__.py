"""Electrical load data pipeline, storage, backup, and exploration package.

User docs:
    Downstream packages (such as `forecasting`) import shared 5-minute domain
    primitives (`INTERVAL_SECONDS`, `RollupAgg`, `SourceSpec`, timestamp and
    identifier validators) and DuckDB/Parquet storage helpers
    (`DuckDbParquetStore`, `ResolvedHierarchySpan`, `hier_join_clauses`,
    `query_cohort_size`) from this public facade. See `forecast_data/README.md`
    for full CLI usage and CC BY 4.0 attribution requirements.

Maintainer docs:
    Modules follow a strict one-way DAG rooted at `models` and `boundaries`.
    This facade imports only `models` and `storage.duckdb_store` (never `cli`,
    `ingest`, `analytics`, or `web`) so the package DAG remains acyclic.
"""
from __future__ import annotations

from forecast_data.models import (
    INTERVAL_SECONDS,
    RollupAgg,
    SourceSpec,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore,
    ResolvedHierarchySpan,
    hier_join_clauses,
    query_cohort_size,
)

__all__ = [
    "DuckDbParquetStore",
    "INTERVAL_SECONDS",
    "ResolvedHierarchySpan",
    "RollupAgg",
    "SourceSpec",
    "hier_join_clauses",
    "query_cohort_size",
    "validate_5m_timestamp",
    "validate_identifier",
    "validate_source_id",
]
