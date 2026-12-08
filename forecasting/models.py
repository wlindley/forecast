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
