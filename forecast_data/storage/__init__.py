"""Parquet + DuckDB analytical storage package for `forecast_data`.

User docs:
    Import `DuckDbParquetStore`, `CompactionSummary`, `ScopedDuckDbConnection`,
    and `SourceFreshnessStats` to manage Hive-partitioned Parquet storage and
    open scoped unified DuckDB views over Parquet + SQLite.

Maintainer docs:
    Thin package facade over `forecast_data.storage.duckdb_store`.
"""
from forecast_data.storage.duckdb_store import (
    CompactionSummary,
    DuckDbParquetStore,
    ScopedDuckDbConnection,
    SourceFreshnessStats,
)

__all__ = [
    "CompactionSummary",
    "DuckDbParquetStore",
    "ScopedDuckDbConnection",
    "SourceFreshnessStats",
]
