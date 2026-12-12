"""Electrical load data pipeline, storage, backup, and exploration package.

User docs:
    Import shared 5-minute UTC primitives, DuckDB/Parquet storage helpers, and
    default `SourceSpec` definitions from `forecast_data` (the public package
    facade). See `forecast_data/README.md` for CLI usage and CC BY 4.0
    attribution requirements.

Maintainer docs:
    Modules follow a strict one-way DAG rooted at `models` and `boundaries`.
    Keep cross-package imports pointed at this `__init__.py` facade so
    downstream packages (`forecasting`) never deep-import internal submodules.
    Boundary protocols are kept minimal so unit tests run cleanly with simple
    hand-written fakes and no mocking frameworks.
"""
from __future__ import annotations

from forecast_data.analytics import AnalyticsService
from forecast_data.boundaries.object_store import GcsCliObjectStore, ObjectStore
from forecast_data.models import (
    INTERVAL_SECONDS,
    BackupRecord,
    IngestRun,
    Observation,
    Quality,
    ReconciliationAudit,
    RollupAgg,
    SourceSpec,
    align_5m_floor,
    to_epoch_utc,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)
from forecast_data.pipeline_health import build_pipeline_health_snapshot
from forecast_data.sources.registry import default_source_specs, live_enabled_source_ids
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore,
    ResolvedHierarchySpan,
    hier_join_clauses,
    query_cohort_size,
)

__all__ = [
    "AnalyticsService",
    "BackupRecord",
    "DuckDbParquetStore",
    "GcsCliObjectStore",
    "INTERVAL_SECONDS",
    "IngestRun",
    "ObjectStore",
    "Observation",
    "Quality",
    "ReconciliationAudit",
    "ResolvedHierarchySpan",
    "RollupAgg",
    "SourceSpec",
    "StateDb",
    "align_5m_floor",
    "build_pipeline_health_snapshot",
    "default_source_specs",
    "hier_join_clauses",
    "live_enabled_source_ids",
    "query_cohort_size",
    "to_epoch_utc",
    "validate_5m_timestamp",
    "validate_identifier",
    "validate_source_id",
]
