"""Backtest evaluation metrics, pluggable scoring registry, and Monte Carlo trial aggregations.

User docs:
    Build per-run backtest summaries with `summarize_backtest_slots(...)` on
    canonical `EvaluatedSlot` sequences, attach compute telemetry via
    `ComputeCost`, extend scoring with custom `ScoringMetric` subclasses in
    `MetricRegistry` / `default_metric_registry()`, and aggregate multi-trial
    Monte Carlo runs via `aggregate_trial_summaries(...)` into
    `TrialDistributionSummary` and `MetricQuantiles`.

Maintainer docs:
    Depends strictly on stdlib, `numpy`, and public package entrypoints
    (`forecast_common.validation`, `forecast_data`, `forecasting`). Reuses
    `EvaluatedSlot`, `CANONICAL_TARGET_QUANTILE`, `pinball_loss`, and
    `evaluate_slots` from `forecasting` so live and offline scoring share
    identical semantics (missing actuals excluded; abstentions count as misses
    in `coverage_pct` and can be penalized via baseline imputation in
    `fallback_pinball_kw`). All value types are `@dataclass(frozen=True)` with
    derived properties as single source of truth and strict JSON round-tripping.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
from forecast_data import validate_identifier
from forecasting import CANONICAL_TARGET_QUANTILE, EvaluatedSlot, evaluate_slots, pinball_loss

_COMPUTE_ALLOWED_KEYS = frozenset({"fit_seconds", "predict_seconds", "peak_rss_mb", "total_seconds"})
_ArrayReducer = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], float | None]


def _require_non_neg_finite(value: object, field_name: str) -> float:
    num = require_finite_float(value, field_name)
    if num < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {num!r}")
    return num


def _require_quantile(value: object, field_name: str = "target_quantile") -> float:
    q = require_finite_float(value, field_name)
    if not (0.0 < q < 1.0):
        raise ValueError(f"{field_name} must be strictly in (0, 1), got {q!r}")
    return q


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


def _validate_slots(slots: Sequence[EvaluatedSlot], field_name: str = "slots") -> tuple[EvaluatedSlot, ...]:
    out: list[EvaluatedSlot] = []
    for item in slots:
        if not isinstance(item, EvaluatedSlot):
            raise TypeError(f"{field_name} entries must be EvaluatedSlot, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


def _vectorized_pinball(
    predicted: NDArray[np.float64], actual: NDArray[np.float64], quantile: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """Vectorized asymmetric pinball loss matching `forecasting.pinball_loss` bit-for-bit."""
    diff = actual - predicted
    return np.asarray(
        np.where(diff > 0.0, quantile * diff, np.where(diff < 0.0, (1.0 - quantile) * (-diff), 0.0)),
        dtype=np.float64,
    )


def _evaluated_arrays(
    slots: Sequence[EvaluatedSlot],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    validated = _validate_slots(slots)
    evaluated = [s for s in validated if s.actual_kw is not None and s.predicted_kw is not None]
    if not evaluated:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    return (
        np.array([s.predicted_kw for s in evaluated], dtype=np.float64),
        np.array([s.actual_kw for s in evaluated], dtype=np.float64),
        np.array([s.quantile for s in evaluated], dtype=np.float64),
    )


@dataclass(frozen=True)
class ComputeCost:
    """Wall-clock training/prediction timing and optional peak RSS telemetry."""

    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    peak_rss_mb: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fit_seconds", _require_non_neg_finite(self.fit_seconds, "fit_seconds"))
        object.__setattr__(self, "predict_seconds", _require_non_neg_finite(self.predict_seconds, "predict_seconds"))
        if self.peak_rss_mb is not None:
            object.__setattr__(self, "peak_rss_mb", _require_non_neg_finite(self.peak_rss_mb, "peak_rss_mb"))

    @property
    def total_seconds(self) -> float:
        return self.fit_seconds + self.predict_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "fit_seconds": self.fit_seconds, "predict_seconds": self.predict_seconds,
            "peak_rss_mb": self.peak_rss_mb, "total_seconds": self.total_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ComputeCost:
        m = _validate_keys(data, allowed=_COMPUTE_ALLOWED_KEYS, required=frozenset(), context="ComputeCost")
        return cls(
            fit_seconds=m.get("fit_seconds", 0.0),
            predict_seconds=m.get("predict_seconds", 0.0),
            peak_rss_mb=m.get("peak_rss_mb"),
        )


class ScoringMetric(ABC):
    """Pluggable evaluation metric evaluated over a sequence of `EvaluatedSlot`s."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique lowercase identifier slug for this metric."""

    @property
    @abstractmethod
    def lower_is_better(self) -> bool:
        """Return True when smaller scores are better (e.g. loss/error), False otherwise."""

    @abstractmethod
    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        """Compute a finite scalar score over `slots`, or `None` when undefined."""


@dataclass(frozen=True)
class _EvaluatedArrayMetric(ScoringMetric):
    """Built-in metric computed over vectorized evaluated `(pred, actual, quantile)` arrays."""

    _name: str
    _lower_is_better: bool
    _reducer: _ArrayReducer

    @property
    def name(self) -> str:
        return self._name

    @property
    def lower_is_better(self) -> bool:
        return self._lower_is_better

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        preds, actuals, quantiles = _evaluated_arrays(slots)
        return None if preds.size == 0 else self._reducer(preds, actuals, quantiles)


class _CoverageMetric(ScoringMetric):
    """Percentage of scored slots covered (`predicted_kw >= actual_kw`, abstentions miss)."""

    @property
    def name(self) -> str:
        return "coverage_pct"

    @property
    def lower_is_better(self) -> bool:
        return False

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        scored = [s for s in _validate_slots(slots) if s.actual_kw is not None]
        if not scored:
            return None
        return (sum(1 for s in scored if s.covered is True) / len(scored)) * 100.0


def _reduce_conditional_shortfall(
    preds: NDArray[np.float64], actuals: NDArray[np.float64], _: NDArray[np.float64]
) -> float | None:
    shortfalls = (actuals - preds)[actuals > preds]
    return None if shortfalls.size == 0 else float(np.mean(shortfalls))


def _validate_metric_score(value: object, metric_name: str) -> float | None:
    return None if value is None else require_finite_float(value, f"metric {metric_name!r} score")


class MetricRegistry:
    """Ordered registry mapping metric identifiers to `ScoringMetric` instances."""

    def __init__(self) -> None:
        self._metrics: dict[str, ScoringMetric] = {}

    def register(self, metric: ScoringMetric) -> None:
        if not isinstance(metric, ScoringMetric):
            raise TypeError(f"metric must be ScoringMetric, got {type(metric).__name__}")
        name = validate_identifier(metric.name, "metric.name")
        if not isinstance(metric.lower_is_better, bool):
            raise ValueError(f"metric {name!r} lower_is_better must be bool, got {metric.lower_is_better!r}")
        if name in self._metrics:
            raise ValueError(f"Duplicate scoring metric registration: {name!r}")
        self._metrics[name] = metric

    def get(self, name: str) -> ScoringMetric:
        if name not in self._metrics:
            raise KeyError(f"Unknown scoring metric: {name!r}")
        return self._metrics[name]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._metrics)

    def evaluate_all(self, slots: Sequence[EvaluatedSlot]) -> tuple[tuple[str, float | None], ...]:
        validated = _validate_slots(slots)
        return tuple(
            (name, _validate_metric_score(metric.score(validated), name))
            for name, metric in self._metrics.items()
        )


def default_metric_registry() -> MetricRegistry:
    """Build a registry pre-populated with all built-in backtesting scoring metrics."""
    registry = MetricRegistry()
    registry.register(_EvaluatedArrayMetric("pinball_kw", True, lambda p, a, q: float(np.mean(_vectorized_pinball(p, a, q)))))
    registry.register(_CoverageMetric())
    registry.register(_EvaluatedArrayMetric("mae_kw", True, lambda p, a, _: float(np.mean(np.abs(p - a)))))
    registry.register(_EvaluatedArrayMetric("rmse_kw", True, lambda p, a, _: float(np.sqrt(np.mean((p - a) ** 2)))))
    registry.register(_EvaluatedArrayMetric("mean_bias_kw", True, lambda p, a, _: float(np.mean(p - a))))
    registry.register(_EvaluatedArrayMetric("mean_excess_kw", True, lambda p, a, _: float(np.mean(np.maximum(0.0, p - a)))))
    registry.register(_EvaluatedArrayMetric("mean_shortfall_kw", True, lambda p, a, _: float(np.mean(np.maximum(0.0, a - p)))))
    registry.register(_EvaluatedArrayMetric("conditional_shortfall_kw", True, _reduce_conditional_shortfall))
    registry.register(_EvaluatedArrayMetric("max_shortfall_kw", True, lambda p, a, _: float(np.max(np.maximum(0.0, a - p)))))
    return registry


__all__ = [
    "CANONICAL_TARGET_QUANTILE", "ComputeCost", "EvaluatedSlot", "MetricRegistry",
    "ScoringMetric", "default_metric_registry", "evaluate_slots", "pinball_loss",
]
