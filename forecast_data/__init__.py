"""Electrical load data pipeline, storage, backup, and exploration package.

User docs:
    Provides canonical 5-minute UTC domain models (`forecast_data.models`) and
    thin external I/O boundaries (`forecast_data.boundaries`) for ingesting,
    storing, backing up, and exploring HeatpumpMonitor.org and NZ EMI
    electrical load datasets. See `forecast_data/README.md` for usage and
    CC BY 4.0 attribution requirements.

Maintainer docs:
    Modules follow a strict one-way DAG rooted at `models` and `boundaries`.
    Boundary protocols are kept minimal so unit tests run cleanly with simple
    hand-written fakes and no mocking frameworks.
"""
from __future__ import annotations

from forecast_data.models import (
    INTERVAL_SECONDS,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)

__all__ = [
    "INTERVAL_SECONDS",
    "validate_5m_timestamp",
    "validate_identifier",
    "validate_source_id",
]
