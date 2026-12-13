"""Pluggable upstream data source protocol, adapters, and registry.

User docs:
    Import the source contract from `forecast_data.sources.base`, the default
    registry from `forecast_data.sources.registry`, or individual adapters and
    pure parsers from `nz_emi`, `nz_emi_{common,hist,live}`, and `heatpump`.

Maintainer docs:
    Strict one-way DAG: `base` -> `models`; `nz_emi_common` -> `models`;
    `nz_emi_{hist,live}` -> `nz_emi_common`, `base`, `models`, `boundaries/http`;
    `nz_emi` -> `nz_emi_*`, `base`, `models`; `heatpump` -> `base`, `models`,
    `boundaries/http`; `registry` -> `nz_emi`, `heatpump`, `base`, `models`.
"""
from forecast_data.sources.base import (
    BackfillPlan,
    BackfillUnit,
    DataSource,
    PollBatch,
    PollContext,
    ReconcileUnit,
    SourceAuthError,
)
from forecast_data.sources.registry import (
    SourceRegistry,
    create_default_sources,
    default_registry,
    default_source_specs,
    live_enabled_source_ids,
)

__all__ = [
    "BackfillPlan",
    "BackfillUnit",
    "DataSource",
    "PollBatch",
    "PollContext",
    "ReconcileUnit",
    "SourceAuthError",
    "SourceRegistry",
    "create_default_sources",
    "default_registry",
    "default_source_specs",
    "live_enabled_source_ids",
]
