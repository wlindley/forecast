"""Immutable forecasting domain value types and self-validating contracts.

User docs:
    Import `HistorySpec`, `SeriesRef`, `HistoryPoint`, `CovariatePoint`,
    `SeriesHistory`, `ForecastContext`, `ForecastRequest`, `Forecast`,
    `ForecasterSpec`, `ArtifactProvenance`, and `ArtifactManifest` from this
    module (or from `forecasting`).

Maintainer docs:
    Leaf module in the `forecasting` DAG (depends only on stdlib and
    `forecast_data.models`). Every dataclass validates invariants at
    construction time so invalid states (unaligned timestamps, lookahead data,
    NaN/Inf, booleans masquerading as ints, path-traversal artifact IDs) are
    unrepresentable.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from forecast_data.models import (
    INTERVAL_SECONDS,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)


def _require_non_neg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_aligned_span(value: object, name: str, *, allow_zero: bool = False) -> int:
    span = _require_non_neg_int(value, name)
    if not allow_zero and span == 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if span % INTERVAL_SECONDS != 0:
        raise ValueError(f"{name} ({span}) must be a multiple of {INTERVAL_SECONDS}s")
    return span


def _require_trimmed_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string, got {value!r}")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


@dataclass(frozen=True)
class HistorySpec:
    """Declarative point-in-time history requirements for a forecaster.

    Window semantics (`INTERVAL_SECONDS = 300`):
      - `lookback_seconds == 0`    -> 0 slots (empty history)
      - `lookback_seconds == 300`  -> 1 slot: `[as_of_utc]`
      - `lookback_seconds == 3600` -> 12 slots: `[as_of_utc - 3300, ..., as_of_utc]`
    """

    lookback_seconds: int = 3600
    covariates: tuple[str, ...] = ()
    include_children: bool = False
    children_lookback_seconds: int | None = None

    def __post_init__(self) -> None:
        _require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=True)
        if not isinstance(self.covariates, tuple):
            raise ValueError(f"covariates must be a tuple of slugs, got {self.covariates!r}")
        validated = tuple(validate_identifier(c, "covariate") for c in self.covariates)
        if len(set(validated)) != len(validated):
            raise ValueError(f"Duplicate covariate names in HistorySpec: {validated!r}")
        if not isinstance(self.include_children, bool):
            raise ValueError(f"include_children must be bool, got {self.include_children!r}")
        if self.children_lookback_seconds is not None:
            if not self.include_children:
                raise ValueError("children_lookback_seconds requires include_children=True")
            child_lb = _require_aligned_span(
                self.children_lookback_seconds, "children_lookback_seconds", allow_zero=True
            )
            if child_lb > self.lookback_seconds:
                raise ValueError("children_lookback_seconds must be <= lookback_seconds")

    @property
    def lookback_steps(self) -> int:
        return self.lookback_seconds // INTERVAL_SECONDS

    @property
    def effective_children_lookback_seconds(self) -> int:
        if not self.include_children:
            return 0
        if self.children_lookback_seconds is not None:
            return self.children_lookback_seconds
        return self.lookback_seconds

    def to_dict(self) -> dict[str, object]:
        return {
            "lookback_seconds": self.lookback_seconds,
            "covariates": list(self.covariates),
            "include_children": self.include_children,
            "children_lookback_seconds": self.children_lookback_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> HistorySpec:
        raw_covs = data.get("covariates", ())
        if not isinstance(raw_covs, (list, tuple)):
            raise ValueError(f"covariates must be a list/tuple, got {raw_covs!r}")
        return cls(
            lookback_seconds=data["lookback_seconds"],  # type: ignore[arg-type]
            covariates=tuple(raw_covs),
            include_children=data["include_children"],  # type: ignore[arg-type]
            children_lookback_seconds=data.get("children_lookback_seconds"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SeriesRef:
    """Generic identifier targeting any series at any level in any source."""

    source: str
    level: str
    key: str | None = None
    cohort_before_utc: int | None = None

    def __post_init__(self) -> None:
        validate_source_id(self.source)
        validate_identifier(self.level, "level")
        if self.key is not None:
            _require_trimmed_str(self.key, "key")
        if self.cohort_before_utc is not None:
            validate_5m_timestamp(self.cohort_before_utc)
        self._validate_level_rules()

    def _validate_level_rules(self) -> None:
        if self.level == "entity":
            if self.key is None or self.cohort_before_utc is not None:
                raise ValueError("entity level requires key and forbids cohort_before_utc")
        elif self.level == "fixed_cohort":
            if self.cohort_before_utc is None or self.key is not None:
                raise ValueError("fixed_cohort level requires cohort_before_utc and forbids key")
        elif self.level in ("fleet_total", "per_active_mean"):
            if self.key is not None or self.cohort_before_utc is not None:
                raise ValueError(f"{self.level} level forbids key and cohort_before_utc")
        elif self.cohort_before_utc is not None:
            raise ValueError(f"cohort_before_utc is only valid for fixed_cohort, got level={self.level!r}")

    @property
    def canonical_id(self) -> str:
        if self.key is not None:
            return f"{self.source}/{self.level}/{self.key}"
        if self.cohort_before_utc is not None:
            return f"{self.source}/{self.level}/before:{self.cohort_before_utc}"
        return f"{self.source}/{self.level}"

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "level": self.level,
            "key": self.key,
            "cohort_before_utc": self.cohort_before_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SeriesRef:
        return cls(
            source=data["source"],  # type: ignore[arg-type]
            level=data["level"],  # type: ignore[arg-type]
            key=data.get("key"),  # type: ignore[arg-type]
            cohort_before_utc=data.get("cohort_before_utc"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class HistoryPoint:
    """Single aligned 5-minute observation point (signed load_kw, raw None if missing)."""

    timestamp_utc: int
    load_kw: float | None
    active_entities: int

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        _require_non_neg_int(self.active_entities, "active_entities")
        if self.load_kw is None:
            if self.active_entities != 0:
                raise ValueError("active_entities must be 0 when load_kw is None")
            return
        if self.active_entities == 0:
            raise ValueError("active_entities must be > 0 when load_kw is present")
        object.__setattr__(self, "load_kw", _require_finite_float(self.load_kw, "load_kw"))


@dataclass(frozen=True, slots=True)
class CovariatePoint:
    """Single aligned 5-minute numeric covariate point."""

    timestamp_utc: int
    value: float

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        object.__setattr__(self, "value", _require_finite_float(self.value, "value"))
