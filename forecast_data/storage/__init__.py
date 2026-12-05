"""Parquet + DuckDB analytical storage package for `forecast_data`."""
from forecast_data.storage.duckdb_store import CompactionSummary, DuckDbParquetStore

__all__ = ["CompactionSummary", "DuckDbParquetStore"]
