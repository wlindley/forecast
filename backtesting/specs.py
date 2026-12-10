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


def _parse_seq(raw: object, field: str) -> tuple[Any, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field} must be a list or tuple, got {raw!r}")
    return tuple(raw)


def _parse_series_ref(raw: object) -> SeriesRef:
    data = _validate_keys(raw, allowed=_SERIES_REF_KEYS, required=_SERIES_REF_REQUIRED, context="SeriesRef")
    return SeriesRef.from_dict(data)


@dataclass(frozen=True)
class ModelCandidateSpec:
    """Declarative specification for one candidate model evaluated in an experiment."""

    alias: str
    name: str
    kind: ModelKind
    params: tuple[tuple[str, ParamValue], ...] = ()
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        validate_path_id(self.alias, "alias")
        validate_identifier(self.name, "name")
        _require_enum(self.kind, ModelKind, "kind")
        _validate_params(self.params)
        if self.kind is ModelKind.ARTIFACT:
            if self.artifact_id is None:
                raise ValueError("ARTIFACT candidate requires artifact_id")
            validate_artifact_id(self.artifact_id)
        elif self.artifact_id is not None:
            raise ValueError(f"artifact_id is only valid for ARTIFACT kind, got kind={self.kind.value!r}")

    @property
    def params_dict(self) -> dict[str, Any]:
        return {k: _thaw_param_value(v) for k, v in self.params}

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "name": self.name,
            "kind": self.kind.value,
            "params": self.params_dict,
            "artifact_id": self.artifact_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelCandidateSpec:
        m = _validate_keys(data, allowed=_CANDIDATE_KEYS, required=_CANDIDATE_REQUIRED, context="ModelCandidateSpec")
        raw_params = m.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise ValueError(f"params must be a mapping, got {raw_params!r}")
        frozen = tuple(
            (require_non_empty_str(k, "params key", trimmed=True), _validate_param_value(v, str(k), allow_list=True))
            for k, v in raw_params.items()
        )
        return cls(
            alias=m["alias"],
            name=m["name"],
            kind=_parse_enum(m["kind"], ModelKind, "kind"),
            params=frozen,
            artifact_id=m.get("artifact_id"),
        )


@dataclass(frozen=True)
class CalendarFilter:
    """Calendar and peak-regime evaluation filter interpreted in `America/Los_Angeles`."""

    months: tuple[int, ...] = ()
    weekdays: tuple[int, ...] = ()
    pacific_hours: tuple[int, ...] = ()
    top_peak_days: int | None = None

    def __post_init__(self) -> None:
        _require_int_set_tuple(self.months, "months", 1, 12)
        _require_int_set_tuple(self.weekdays, "weekdays", 0, 6)
        _require_int_set_tuple(self.pacific_hours, "pacific_hours", 0, 23)
        if self.top_peak_days is not None:
            require_pos_int(self.top_peak_days, "top_peak_days")

    @property
    def is_empty(self) -> bool:
        return not (self.months or self.weekdays or self.pacific_hours or self.top_peak_days is not None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "months": list(self.months),
            "weekdays": list(self.weekdays),
            "pacific_hours": list(self.pacific_hours),
            "top_peak_days": self.top_peak_days,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalendarFilter:
        m = _validate_keys(data, allowed=_CALENDAR_KEYS, required=frozenset(), context="CalendarFilter")
        return cls(
            months=_parse_seq(m.get("months", ()), "months"),
            weekdays=_parse_seq(m.get("weekdays", ()), "weekdays"),
            pacific_hours=_parse_seq(m.get("pacific_hours", ()), "pacific_hours"),
            top_peak_days=m.get("top_peak_days"),
        )


@dataclass(frozen=True)
class HistorySubset:
    """Half-open 5-minute UTC span `[start_utc, end_utc)` with optional regime filtering."""

    start_utc: int
    end_utc: int
    calendar_filter: CalendarFilter | None = None
    reconciled_only: bool = False

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.end_utc)
        if self.start_utc >= self.end_utc:
            raise ValueError(f"start_utc ({self.start_utc}) must be < end_utc ({self.end_utc})")
        if self.calendar_filter is not None and not isinstance(self.calendar_filter, CalendarFilter):
            raise ValueError(f"calendar_filter must be CalendarFilter or None, got {self.calendar_filter!r}")
        _require_bool(self.reconciled_only, "reconciled_only")

    @property
    def duration_seconds(self) -> int:
        return self.end_utc - self.start_utc

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "calendar_filter": self.calendar_filter.to_dict() if self.calendar_filter is not None else None,
            "reconciled_only": self.reconciled_only,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HistorySubset:
        m = _validate_keys(data, allowed=_SUBSET_KEYS, required=_SUBSET_REQUIRED, context="HistorySubset")
        raw_cf = m.get("calendar_filter")
        cf = CalendarFilter.from_dict(raw_cf) if raw_cf is not None else None
        return cls(
            start_utc=m["start_utc"],
            end_utc=m["end_utc"],
            calendar_filter=cf,
            reconciled_only=m.get("reconciled_only", False),
        )


@dataclass(frozen=True)
class WalkForwardPolicy:
    """Expanding or sliding walk-forward refit and leak-free embargo policy."""

    window_type: WindowType
    initial_train_seconds: int
    refit_cadence_seconds: int | None = None
    origin_stride_seconds: int = INTERVAL_SECONDS
    embargo_seconds: int | None = None

    def __post_init__(self) -> None:
        if self.window_type not in ("expanding", "sliding"):
            raise ValueError(f"window_type must be 'expanding' or 'sliding', got {self.window_type!r}")
        require_aligned_span(self.initial_train_seconds, "initial_train_seconds", allow_zero=False)
        if self.refit_cadence_seconds is not None:
            require_aligned_span(self.refit_cadence_seconds, "refit_cadence_seconds", allow_zero=False)
        require_aligned_span(self.origin_stride_seconds, "origin_stride_seconds", allow_zero=False)
        if self.embargo_seconds is not None:
            require_aligned_span(self.embargo_seconds, "embargo_seconds", allow_zero=False)

    def effective_embargo_seconds(self, horizon_seconds: int) -> int:
        """Return effective embargo (>= `horizon_seconds`) or raise `ValueError`."""
        horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        if self.embargo_seconds is None:
            return horizon
        if self.embargo_seconds < horizon:
            raise ValueError(f"embargo_seconds ({self.embargo_seconds}) must be >= horizon_seconds ({horizon})")
        return self.embargo_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_type": self.window_type,
            "initial_train_seconds": self.initial_train_seconds,
            "refit_cadence_seconds": self.refit_cadence_seconds,
            "origin_stride_seconds": self.origin_stride_seconds,
            "embargo_seconds": self.embargo_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WalkForwardPolicy:
        m = _validate_keys(data, allowed=_WF_KEYS, required=_WF_REQUIRED, context="WalkForwardPolicy")
        return cls(
            window_type=m["window_type"],
            initial_train_seconds=m["initial_train_seconds"],
            refit_cadence_seconds=m.get("refit_cadence_seconds"),
            origin_stride_seconds=m.get("origin_stride_seconds", INTERVAL_SECONDS),
            embargo_seconds=m.get("embargo_seconds"),
        )


