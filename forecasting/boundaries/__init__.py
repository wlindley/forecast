"""External storage boundary contracts for the `forecasting` package.

User docs:
    Import `ActiveForecasterEntry`, `ForecasterScheduleStore`, `ParamValue`,
    and `validate_forecaster_id` from `forecasting.boundaries` (or `forecasting`).

Maintainer docs:
    Thin facade subpackage isolating abstract store boundaries (`ABC`s) and
    their immutable record types from concrete SQLite and in-memory
    implementations so the module DAG stays strictly one-way.
"""
from __future__ import annotations

from forecasting.boundaries.stores import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ParamValue,
    validate_forecaster_id,
)

__all__ = [
    "ActiveForecasterEntry",
    "ForecasterScheduleStore",
    "ParamValue",
    "validate_forecaster_id",
]
