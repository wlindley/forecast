"""External storage boundary contracts for the `forecasting` package.

User docs:
    Import `ActiveForecasterEntry`, `IssuedForecastRecord`,
    `ForecasterScheduleStore`, `ForecastLogStore`, `ParamValue`, and
    `validate_forecaster_id` from `forecasting.boundaries` (or `forecasting`).

Maintainer docs:
    Thin facade subpackage isolating abstract store boundaries (`ABC`s) and
    their immutable record types from concrete SQLite and in-memory
    implementations so the module DAG stays strictly one-way.
"""
from __future__ import annotations

from forecasting.boundaries.candidates import (
    CANDIDATE_REGISTRY_FILENAME,
    CANDIDATE_REGISTRY_SCHEMA_VERSION,
    CANDIDATE_RUN_MODES,
    CandidateIdentityKey,
    CandidateRecord,
    CandidateRegistry,
    CandidateRegistryStore,
    CandidateSeriesScore,
    derive_artifact_bucket_uri,
    validate_gcs_uri,
)
from forecasting.boundaries.stores import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ForecastLogStore,
    IssuedForecastRecord,
    ParamValue,
    normalize_params,
    validate_forecaster_id,
)

__all__ = [
    "CANDIDATE_REGISTRY_FILENAME",
    "CANDIDATE_REGISTRY_SCHEMA_VERSION",
    "CANDIDATE_RUN_MODES",
    "ActiveForecasterEntry",
    "CandidateIdentityKey",
    "CandidateRecord",
    "CandidateRegistry",
    "CandidateRegistryStore",
    "CandidateSeriesScore",
    "ForecasterScheduleStore",
    "ForecastLogStore",
    "IssuedForecastRecord",
    "ParamValue",
    "derive_artifact_bucket_uri",
    "normalize_params",
    "validate_forecaster_id",
    "validate_gcs_uri",
]
