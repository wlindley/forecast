"""Immutable experiment, subset, walk-forward, and Monte Carlo specifications.

User docs:
    Construct validated experiment configurations programmatically via
    `ExperimentSpec`, `ModelCandidateSpec`, `CalendarFilter`, `HistorySubset`,
    `WalkForwardPolicy`, `StressConfig`, and `MonteCarloSpec`, or load them
    from JSON/YAML files via `load_experiment_spec(path)`.

Maintainer docs:
    Leaf module of the `backtesting` package DAG (depends only on stdlib,
    `yaml`, `forecast_common.validation`, `forecast_data`, and `forecasting`).
    All value types are `@dataclass(frozen=True)` with fail-fast validation
    in `__post_init__` and strict unknown-key rejection in `from_dict()`.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
    require_pos_int,
    validate_path_id,
)
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp, validate_identifier
from forecasting import SeriesRef, require_aligned_span, validate_artifact_id

PACIFIC_TZ_NAME = "America/Los_Angeles"
WindowType = Literal["expanding", "sliding"]
ParamScalar = bool | int | float | str | None
ParamValue = ParamScalar | tuple[ParamScalar, ...]
_E = TypeVar("_E", bound=Enum)

_SERIES_REF_KEYS = frozenset({"source", "level", "key", "cohort_before_utc"})
_SERIES_REF_REQUIRED = frozenset({"source", "level"})
_CANDIDATE_KEYS = frozenset({"alias", "name", "kind", "params", "artifact_id"})
_CANDIDATE_REQUIRED = frozenset({"alias", "name", "kind"})
_CALENDAR_KEYS = frozenset({"months", "weekdays", "pacific_hours", "top_peak_days"})
_SUBSET_KEYS = frozenset({"start_utc", "end_utc", "calendar_filter", "reconciled_only"})
_SUBSET_REQUIRED = frozenset({"start_utc", "end_utc"})
_WF_KEYS = frozenset(
    {"window_type", "initial_train_seconds", "refit_cadence_seconds", "origin_stride_seconds", "embargo_seconds"}
)
_WF_REQUIRED = frozenset({"window_type", "initial_train_seconds"})
_STRESS_KEYS = frozenset(
    {"residual_scale", "upper_tail_boost", "level_shift_kw", "missingness_rate", "outage_block_steps"}
)
_MC_KEYS = frozenset(
    {
        "calibration_start_utc",
        "calibration_end_utc",
        "duration_seconds",
        "generator",
        "trials",
        "seed_base",
        "train_on_synthetic",
        "stress",
    }
)
_MC_REQUIRED = frozenset({"calibration_start_utc", "calibration_end_utc", "duration_seconds"})
_EXP_KEYS = frozenset(
    {
        "name",
        "mode",
        "models",
        "series",
        "subset",
        "walk_forward",
        "horizons_seconds",
        "target_quantiles",
        "monte_carlo",
        "include_persistence_baseline",
        "save_artifact_prefix",
    }
)
_EXP_REQUIRED = frozenset({"name", "mode", "models", "series", "subset", "walk_forward"})


class RunMode(str, Enum):
    """Execution mode for a backtesting experiment."""

    VERIFY = "verify"
    TRAIN_AND_VERIFY = "train_and_verify"
    MONTE_CARLO = "monte_carlo"


class ModelKind(str, Enum):
    """Instantiation mechanism for a candidate forecaster."""

    DIRECT = "direct"
    TRAINABLE = "trainable"
    ARTIFACT = "artifact"


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be bool, got {value!r}")
    return value


def _require_enum(value: object, enum_cls: type[_E], field: str) -> _E:
    if not isinstance(value, enum_cls):
        raise ValueError(f"{field} must be a {enum_cls.__name__}, got {value!r}")
    return value


def _parse_enum(value: object, enum_cls: type[_E], field: str) -> _E:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            raise ValueError(f"Invalid {field}: {value!r}") from exc
    raise ValueError(f"{field} must be {enum_cls.__name__} or str, got {value!r}")


def _validate_keys(
    data: object, *, allowed: frozenset[str], required: frozenset[str], context: str
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = sorted(str(k) for k in keys - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {context}: {unknown}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required keys in {context}: {missing}")
    return data


def _require_int_set_tuple(values: object, field: str, lo: int, hi: int) -> tuple[int, ...]:
    if not isinstance(values, tuple):
        raise ValueError(f"{field} must be a tuple of ints, got {values!r}")
    seen: set[int] = set()
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or not (lo <= item <= hi):
            raise ValueError(f"{field} entries must be ints in [{lo}, {hi}], got {item!r}")
        if item in seen:
            raise ValueError(f"Duplicate entry in {field}: {item!r}")
        seen.add(item)
    return values


def _require_quantile(value: object, field: str = "target_quantile") -> float:
    q = require_finite_float(value, field)
    if not (0.0 < q < 1.0):
        raise ValueError(f"{field} must be strictly in (0, 1), got {q!r}")
    return q


def _validate_param_scalar(value: object, key: str) -> ParamScalar:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"param {key!r} must be finite, got {value!r}")
        return value
    raise ValueError(f"Unsupported param value for {key!r}: {value!r}")


def _validate_param_value(value: object, key: str, *, allow_list: bool = False) -> ParamValue:
    if isinstance(value, tuple) or (allow_list and isinstance(value, list)):
        return tuple(_validate_param_scalar(item, key) for item in value)
    return _validate_param_scalar(value, key)


def _thaw_param_value(value: ParamValue) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _validate_params(params: object) -> tuple[tuple[str, ParamValue], ...]:
    if not isinstance(params, tuple):
        raise ValueError(f"params must be a tuple of (key, value) pairs, got {params!r}")
    seen: set[str] = set()
    validated: list[tuple[str, ParamValue]] = []
    for entry in params:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid params entry: {entry!r}")
        key = require_non_empty_str(entry[0], "params key", trimmed=True)
        if key in seen:
            raise ValueError(f"Duplicate params key: {key!r}")
        seen.add(key)
        validated.append((key, _validate_param_value(entry[1], key)))
    return tuple(validated)


