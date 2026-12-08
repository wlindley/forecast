"""Parquet + DuckDB analytical storage package for `forecast_data`."""
from forecast_data.storage.duckdb_store import (
    CompactionSummary,
    DuckDbParquetStore,
    FleetAggregatePoint,
    RollupPoint,
    SourceFreshnessStats,
)

__all__ = [
    "CompactionSummary",
    "DuckDbParquetStore",
    "FleetAggregatePoint",
    "RollupPoint",
    "SourceFreshnessStats",
]
