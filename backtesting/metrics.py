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
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import validate_identifier
from forecasting import CANONICAL_TARGET_QUANTILE, EvaluatedSlot, evaluate_slots, pinball_loss

_COMPUTE_ALLOWED_KEYS = frozenset({"fit_seconds", "predict_seconds", "peak_rss_mb", "total_seconds"})
_QUANTILE_KEYS = frozenset({"n_valid", "mean", "std", "min", "p05", "p50", "p95", "max"})
_DISTRIBUTION_METRIC_FIELDS = (
    "mean_pinball_kw", "normalized_pinball_pct", "pinball_skill_score", "coverage_pct",
    "mean_excess_kw", "max_shortfall_kw", "abstention_rate_pct", "mae_kw", "rmse_kw",
)
_TRIAL_DIST_REQUIRED_KEYS = frozenset(
    {"trial_count", "target_quantile", "sla_target_coverage_pct", "sla_pass_count", *_DISTRIBUTION_METRIC_FIELDS}
)
_TRIAL_DIST_ALLOWED_KEYS = _TRIAL_DIST_REQUIRED_KEYS | frozenset({"sla_pass_rate_pct"})
_SUMMARY_REQUIRED_KEYS = frozenset(
    {
        "total_slots", "evaluated_slots", "abstained_slots", "covered_slots", "missing_actual_slots",
        "target_quantile", "mean_pinball_kw", "reference_mean_actual_kw", "mean_excess_kw",
        "mean_shortfall_kw", "max_shortfall_kw", "mae_kw", "rmse_kw", "mean_bias_kw",
    }
)
_SUMMARY_ALLOWED_KEYS = _SUMMARY_REQUIRED_KEYS | frozenset(
    {
        "baseline_pinball_kw", "fallback_pinball_kw", "custom_metrics", "compute",
        "scored_slots", "exceedance_count", "coverage_pct", "exceedance_rate_pct",
        "abstention_rate_pct", "normalized_pinball_pct", "pinball_skill_score",
        "conditional_shortfall_kw",
    }
)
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


def _validate_custom_metrics(items: object) -> tuple[tuple[str, float | None], ...]:
    if not isinstance(items, tuple):
        raise ValueError(f"custom_metrics must be a tuple of (name, score) pairs, got {items!r}")
    seen: set[str] = set()
    validated: list[tuple[str, float | None]] = []
    for entry in items:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid custom_metrics entry: {entry!r}")
        name = validate_identifier(entry[0], "custom_metrics name")
        if name in seen:
            raise ValueError(f"Duplicate custom_metrics entry: {name!r}")
        seen.add(name)
        validated.append((name, _validate_metric_score(entry[1], name)))
    return tuple(validated)


def _validate_unique_slots(slots: Sequence[EvaluatedSlot], field_name: str) -> tuple[EvaluatedSlot, ...]:
    validated = _validate_slots(slots, field_name)
    seen: set[int] = set()
    for slot in validated:
        if slot.target_utc in seen:
            raise ValueError(f"Duplicate target_utc {slot.target_utc} in {field_name}")
        seen.add(slot.target_utc)
    return validated


@dataclass(frozen=True)
class BacktestEvaluationSummary:
    """Immutable aggregate objective, coverage, anti-gaming, and error summary for one backtest."""

    total_slots: int
    evaluated_slots: int
    abstained_slots: int
    covered_slots: int
    missing_actual_slots: int
    target_quantile: float
    mean_pinball_kw: float | None
    reference_mean_actual_kw: float | None
    mean_excess_kw: float | None
    mean_shortfall_kw: float | None
    max_shortfall_kw: float | None
    mae_kw: float | None
    rmse_kw: float | None
    mean_bias_kw: float | None
    baseline_pinball_kw: float | None = None
    fallback_pinball_kw: float | None = None
    custom_metrics: tuple[tuple[str, float | None], ...] = ()
    compute: ComputeCost = ComputeCost()

    def __post_init__(self) -> None:
        self._validate_counts()
        self._validate_eval_metrics()
        self._validate_extras()

    def _validate_counts(self) -> None:
        for name in ("total_slots", "evaluated_slots", "abstained_slots", "covered_slots", "missing_actual_slots"):
            require_non_neg_int(getattr(self, name), name)
        if self.covered_slots > self.evaluated_slots:
            raise ValueError("covered_slots cannot exceed evaluated_slots")
        if self.evaluated_slots + self.abstained_slots + self.missing_actual_slots != self.total_slots:
            raise ValueError("evaluated_slots + abstained_slots + missing_actual_slots must equal total_slots")
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile, "target_quantile"))

    def _validate_eval_metrics(self) -> None:
        non_neg_fields = ("mean_pinball_kw", "mean_excess_kw", "mean_shortfall_kw", "max_shortfall_kw", "mae_kw", "rmse_kw")
        for name in (*non_neg_fields, "mean_bias_kw"):
            val = getattr(self, name)
            if self.evaluated_slots == 0:
                if val is not None:
                    raise ValueError(f"{name} must be None when evaluated_slots == 0")
            else:
                if val is None:
                    raise ValueError(f"{name} is required when evaluated_slots > 0")
                checker = _require_non_neg_finite if name in non_neg_fields else require_finite_float
                object.__setattr__(self, name, checker(val, name))
        if self.evaluated_slots > 0:
            assert self.mean_shortfall_kw is not None and self.max_shortfall_kw is not None
            assert self.mae_kw is not None and self.rmse_kw is not None
            if self.mean_shortfall_kw > self.max_shortfall_kw + 1e-12:
                raise ValueError("mean_shortfall_kw cannot exceed max_shortfall_kw")
            if self.exceedance_count == 0 and (self.mean_shortfall_kw > 0.0 or self.max_shortfall_kw > 0.0):
                raise ValueError("shortfall metrics must be 0.0 when exceedance_count == 0")
            if self.mae_kw > self.rmse_kw + 1e-12:
                raise ValueError("mae_kw cannot exceed rmse_kw")

    def _validate_extras(self) -> None:
        if self.reference_mean_actual_kw is not None:
            object.__setattr__(
                self, "reference_mean_actual_kw",
                require_finite_float(self.reference_mean_actual_kw, "reference_mean_actual_kw"),
            )
        for name in ("baseline_pinball_kw", "fallback_pinball_kw"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, _require_non_neg_finite(val, name))
        object.__setattr__(self, "custom_metrics", _validate_custom_metrics(self.custom_metrics))
        if not isinstance(self.compute, ComputeCost):
            raise ValueError(f"compute must be ComputeCost, got {self.compute!r}")

    @property
    def scored_slots(self) -> int:
        return self.evaluated_slots + self.abstained_slots

    @property
    def exceedance_count(self) -> int:
        return self.evaluated_slots - self.covered_slots

    @property
    def coverage_pct(self) -> float | None:
        return None if self.scored_slots == 0 else (self.covered_slots / self.scored_slots) * 100.0

    @property
    def exceedance_rate_pct(self) -> float | None:
        # Scored-slot denominator partitions scored slots into covered + exceedance + abstained == 100%.
        return None if self.scored_slots == 0 else (self.exceedance_count / self.scored_slots) * 100.0

    @property
    def abstention_rate_pct(self) -> float | None:
        return None if self.scored_slots == 0 else (self.abstained_slots / self.scored_slots) * 100.0

    @property
    def normalized_pinball_pct(self) -> float | None:
        if self.mean_pinball_kw is None or self.reference_mean_actual_kw is None or self.reference_mean_actual_kw <= 0.0:
            return None
        return (self.mean_pinball_kw / self.reference_mean_actual_kw) * 100.0

    @property
    def pinball_skill_score(self) -> float | None:
        if self.mean_pinball_kw is None or self.baseline_pinball_kw is None or self.baseline_pinball_kw <= 0.0:
            return None
        return 1.0 - (self.mean_pinball_kw / self.baseline_pinball_kw)

    @property
    def conditional_shortfall_kw(self) -> float | None:
        # Shortfall is zero on covered slots, so sum(shortfall) / exceedance_count is exact.
        if self.mean_shortfall_kw is None or self.exceedance_count == 0:
            return None
        return self.mean_shortfall_kw * (self.evaluated_slots / self.exceedance_count)

    @property
    def custom_metrics_dict(self) -> dict[str, float | None]:
        return dict(self.custom_metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots, "scored_slots": self.scored_slots,
            "evaluated_slots": self.evaluated_slots, "abstained_slots": self.abstained_slots,
            "missing_actual_slots": self.missing_actual_slots, "covered_slots": self.covered_slots,
            "exceedance_count": self.exceedance_count, "coverage_pct": self.coverage_pct,
            "exceedance_rate_pct": self.exceedance_rate_pct, "abstention_rate_pct": self.abstention_rate_pct,
            "target_quantile": self.target_quantile, "mean_pinball_kw": self.mean_pinball_kw,
            "reference_mean_actual_kw": self.reference_mean_actual_kw,
            "normalized_pinball_pct": self.normalized_pinball_pct,
            "mean_excess_kw": self.mean_excess_kw, "mean_shortfall_kw": self.mean_shortfall_kw,
            "conditional_shortfall_kw": self.conditional_shortfall_kw, "max_shortfall_kw": self.max_shortfall_kw,
            "baseline_pinball_kw": self.baseline_pinball_kw, "pinball_skill_score": self.pinball_skill_score,
            "fallback_pinball_kw": self.fallback_pinball_kw, "mae_kw": self.mae_kw,
            "rmse_kw": self.rmse_kw, "mean_bias_kw": self.mean_bias_kw,
            "custom_metrics": self.custom_metrics_dict, "compute": self.compute.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BacktestEvaluationSummary:
        m = _validate_keys(
            data, allowed=_SUMMARY_ALLOWED_KEYS, required=_SUMMARY_REQUIRED_KEYS, context="BacktestEvaluationSummary"
        )
        raw_custom = m.get("custom_metrics", {})
        if not isinstance(raw_custom, Mapping):
            raise ValueError(f"custom_metrics must be a mapping, got {raw_custom!r}")
        raw_compute = m.get("compute")
        compute = ComputeCost() if raw_compute is None else ComputeCost.from_dict(raw_compute)
        return cls(
            total_slots=m["total_slots"], evaluated_slots=m["evaluated_slots"],
            abstained_slots=m["abstained_slots"], covered_slots=m["covered_slots"],
            missing_actual_slots=m["missing_actual_slots"], target_quantile=m["target_quantile"],
            mean_pinball_kw=m["mean_pinball_kw"], reference_mean_actual_kw=m["reference_mean_actual_kw"],
            mean_excess_kw=m["mean_excess_kw"], mean_shortfall_kw=m["mean_shortfall_kw"],
            max_shortfall_kw=m["max_shortfall_kw"], mae_kw=m["mae_kw"],
            rmse_kw=m["rmse_kw"], mean_bias_kw=m["mean_bias_kw"],
            baseline_pinball_kw=m.get("baseline_pinball_kw"), fallback_pinball_kw=m.get("fallback_pinball_kw"),
            custom_metrics=tuple((k, v) for k, v in raw_custom.items()), compute=compute,
        )


def _compute_baseline_and_fallback(
    scored: Sequence[EvaluatedSlot], baseline_slots: Sequence[EvaluatedSlot], quantile: float
) -> tuple[float | None, float | None]:
    baseline_by_ts = {s.target_utc: s for s in _validate_unique_slots(baseline_slots, "baseline_slots")}
    base_preds: list[float] = []
    base_actuals: list[float] = []
    fb_preds: list[float] = []
    fb_actuals: list[float] = []
    for slot in scored:
        assert slot.actual_kw is not None
        base = baseline_by_ts.get(slot.target_utc)
        if base is not None and base.actual_kw is not None:
            if not math.isclose(slot.actual_kw, base.actual_kw, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"baseline actual_kw ({base.actual_kw}) != slot actual_kw ({slot.actual_kw}) at {slot.target_utc}"
                )
            if base.predicted_kw is not None:
                base_preds.append(base.predicted_kw)
                base_actuals.append(slot.actual_kw)
        eff_pred = slot.predicted_kw if slot.predicted_kw is not None else (base.predicted_kw if base is not None else None)
        if eff_pred is not None:
            fb_preds.append(eff_pred)
            fb_actuals.append(slot.actual_kw)
    base_pb = None if not base_preds else float(np.mean(_vectorized_pinball(np.array(base_preds), np.array(base_actuals), quantile)))
    fb_pb = None if not fb_preds else float(np.mean(_vectorized_pinball(np.array(fb_preds), np.array(fb_actuals), quantile)))
    return base_pb, fb_pb


def _evaluate_custom_metrics(
    custom_metrics: Sequence[ScoringMetric], validated_slots: Sequence[EvaluatedSlot]
) -> tuple[tuple[str, float | None], ...]:
    if not custom_metrics:
        return ()
    reg = MetricRegistry()
    for metric in custom_metrics:
        reg.register(metric)
    return reg.evaluate_all(validated_slots)


def _compute_evaluated_stats(
    evaluated: Sequence[EvaluatedSlot], quantile: float
) -> tuple[int, float | None, float | None, float | None, float | None, float | None, float | None, float | None]:
    if not evaluated:
        return 0, None, None, None, None, None, None, None
    preds = np.array([s.predicted_kw for s in evaluated], dtype=np.float64)
    actuals = np.array([s.actual_kw for s in evaluated], dtype=np.float64)
    diff = preds - actuals
    shortfalls = np.maximum(0.0, -diff)
    return (
        int(np.count_nonzero(preds >= actuals)),
        float(np.mean(_vectorized_pinball(preds, actuals, quantile))),
        float(np.mean(np.maximum(0.0, diff))),
        float(np.mean(shortfalls)),
        float(np.max(shortfalls)),
        float(np.mean(np.abs(diff))),
        float(np.sqrt(np.mean(diff * diff))),
        float(np.mean(diff)),
    )


def summarize_backtest_slots(
    slots: Sequence[EvaluatedSlot],
    *,
    target_quantile: float = CANONICAL_TARGET_QUANTILE,
    baseline_slots: Sequence[EvaluatedSlot] | None = None,
    reference_mean_actual_kw: float | None = None,
    custom_metrics: Sequence[ScoringMetric] = (),
    compute: ComputeCost = ComputeCost(),
) -> BacktestEvaluationSummary:
    """Vectorized summary of `EvaluatedSlot`s with optional baseline skill & fallback scoring."""
    q = _require_quantile(target_quantile, "target_quantile")
    validated = _validate_unique_slots(slots, "slots")
    scored = [s for s in validated if s.actual_kw is not None]
    evaluated = [s for s in scored if s.predicted_kw is not None]
    ref_mean = (
        require_finite_float(reference_mean_actual_kw, "reference_mean_actual_kw")
        if reference_mean_actual_kw is not None
        else (float(np.mean(np.array([s.actual_kw for s in scored], dtype=np.float64))) if scored else None)
    )
    base_pb, fb_pb = (
        _compute_baseline_and_fallback(scored, baseline_slots, q) if baseline_slots is not None else (None, None)
    )
    covered, mean_pb, mean_ex, mean_sf, max_sf, mae, rmse, bias = _compute_evaluated_stats(evaluated, q)
    return BacktestEvaluationSummary(
        total_slots=len(validated), evaluated_slots=len(evaluated), abstained_slots=len(scored) - len(evaluated),
        covered_slots=covered, missing_actual_slots=len(validated) - len(scored), target_quantile=q,
        mean_pinball_kw=mean_pb, reference_mean_actual_kw=ref_mean, mean_excess_kw=mean_ex,
        mean_shortfall_kw=mean_sf, max_shortfall_kw=max_sf, mae_kw=mae, rmse_kw=rmse, mean_bias_kw=bias,
        baseline_pinball_kw=base_pb, fallback_pinball_kw=fb_pb,
        custom_metrics=_evaluate_custom_metrics(custom_metrics, validated), compute=compute,
    )


@dataclass(frozen=True)
class MetricQuantiles:
    """Empirical distribution summary (population std `ddof=0`) over valid trial values."""

    n_valid: int
    mean: float | None
    std: float | None
    min: float | None
    p05: float | None
    p50: float | None
    p95: float | None
    max: float | None

    def __post_init__(self) -> None:
        require_non_neg_int(self.n_valid, "n_valid")
        stat_fields = ("mean", "std", "min", "p05", "p50", "p95", "max")
        if self.n_valid == 0:
            for name in stat_fields:
                if getattr(self, name) is not None:
                    raise ValueError(f"{name} must be None when n_valid == 0")
            return
        for name in stat_fields:
            val = getattr(self, name)
            if val is None:
                raise ValueError(f"{name} is required when n_valid > 0")
            checker = _require_non_neg_finite if name == "std" else require_finite_float
            object.__setattr__(self, name, checker(val, name))
        self._validate_order()

    def _validate_order(self) -> None:
        assert self.min is not None and self.p05 is not None and self.p50 is not None
        assert self.p95 is not None and self.max is not None and self.mean is not None
        ordered = (self.min, self.p05, self.p50, self.p95, self.max)
        if any(a > b + 1e-12 for a, b in zip(ordered, ordered[1:], strict=False)):
            raise ValueError(f"Quantiles must be non-decreasing: {ordered!r}")
        if not (self.min - 1e-12 <= self.mean <= self.max + 1e-12):
            raise ValueError(f"mean ({self.mean}) must lie within [{self.min}, {self.max}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_valid": self.n_valid, "mean": self.mean, "std": self.std, "min": self.min,
            "p05": self.p05, "p50": self.p50, "p95": self.p95, "max": self.max,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricQuantiles:
        m = _validate_keys(data, allowed=_QUANTILE_KEYS, required=_QUANTILE_KEYS, context="MetricQuantiles")
        return cls(
            n_valid=m["n_valid"], mean=m["mean"], std=m["std"], min=m["min"],
            p05=m["p05"], p50=m["p50"], p95=m["p95"], max=m["max"],
        )


@dataclass(frozen=True)
class TrialDistributionSummary:
    """Monte Carlo N-trial distribution across key backtest metrics and SLA compliance."""

    trial_count: int
    target_quantile: float
    sla_target_coverage_pct: float
    sla_pass_count: int
    mean_pinball_kw: MetricQuantiles
    normalized_pinball_pct: MetricQuantiles
    pinball_skill_score: MetricQuantiles
    coverage_pct: MetricQuantiles
    mean_excess_kw: MetricQuantiles
    max_shortfall_kw: MetricQuantiles
    abstention_rate_pct: MetricQuantiles
    mae_kw: MetricQuantiles
    rmse_kw: MetricQuantiles

    def __post_init__(self) -> None:
        require_pos_int(self.trial_count, "trial_count")
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile, "target_quantile"))
        sla = require_finite_float(self.sla_target_coverage_pct, "sla_target_coverage_pct")
        if not (0.0 <= sla <= 100.0):
            raise ValueError(f"sla_target_coverage_pct must be in [0, 100], got {sla!r}")
        object.__setattr__(self, "sla_target_coverage_pct", sla)
        require_non_neg_int(self.sla_pass_count, "sla_pass_count")
        if self.sla_pass_count > self.trial_count:
            raise ValueError("sla_pass_count cannot exceed trial_count")
        for field in _DISTRIBUTION_METRIC_FIELDS:
            q = getattr(self, field)
            if not isinstance(q, MetricQuantiles):
                raise ValueError(f"{field} must be MetricQuantiles, got {q!r}")
            if q.n_valid > self.trial_count:
                raise ValueError(f"{field}.n_valid ({q.n_valid}) cannot exceed trial_count ({self.trial_count})")

    @property
    def sla_pass_rate_pct(self) -> float:
        return (self.sla_pass_count / self.trial_count) * 100.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "trial_count": self.trial_count,
            "target_quantile": self.target_quantile,
            "sla_target_coverage_pct": self.sla_target_coverage_pct,
            "sla_pass_count": self.sla_pass_count,
            "sla_pass_rate_pct": self.sla_pass_rate_pct,
        }
        for field in _DISTRIBUTION_METRIC_FIELDS:
            out[field] = getattr(self, field).to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialDistributionSummary:
        m = _validate_keys(
            data, allowed=_TRIAL_DIST_ALLOWED_KEYS, required=_TRIAL_DIST_REQUIRED_KEYS,
            context="TrialDistributionSummary",
        )
        return cls(
            trial_count=m["trial_count"], target_quantile=m["target_quantile"],
            sla_target_coverage_pct=m["sla_target_coverage_pct"], sla_pass_count=m["sla_pass_count"],
            mean_pinball_kw=MetricQuantiles.from_dict(m["mean_pinball_kw"]),
            normalized_pinball_pct=MetricQuantiles.from_dict(m["normalized_pinball_pct"]),
            pinball_skill_score=MetricQuantiles.from_dict(m["pinball_skill_score"]),
            coverage_pct=MetricQuantiles.from_dict(m["coverage_pct"]),
            mean_excess_kw=MetricQuantiles.from_dict(m["mean_excess_kw"]),
            max_shortfall_kw=MetricQuantiles.from_dict(m["max_shortfall_kw"]),
            abstention_rate_pct=MetricQuantiles.from_dict(m["abstention_rate_pct"]),
            mae_kw=MetricQuantiles.from_dict(m["mae_kw"]),
            rmse_kw=MetricQuantiles.from_dict(m["rmse_kw"]),
        )


def _compute_metric_quantiles(values: Sequence[float | None]) -> MetricQuantiles:
    valid = [v for v in values if v is not None]
    if not valid:
        return MetricQuantiles(0, None, None, None, None, None, None, None)
    arr = np.array(valid, dtype=np.float64)
    p05, p50, p95 = np.percentile(arr, [5.0, 50.0, 95.0])
    return MetricQuantiles(
        n_valid=int(arr.size),
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=0)),
        min=float(np.min(arr)),
        p05=float(p05),
        p50=float(p50),
        p95=float(p95),
        max=float(np.max(arr)),
    )


def aggregate_trial_summaries(
    trials: Sequence[BacktestEvaluationSummary],
    *,
    sla_target_coverage_pct: float | None = None,
) -> TrialDistributionSummary:
    """Aggregate a non-empty sequence of Monte Carlo per-trial summaries into empirical quantiles."""
    if not trials:
        raise ValueError("trials must be non-empty")
    for item in trials:
        if not isinstance(item, BacktestEvaluationSummary):
            raise TypeError(f"trials entries must be BacktestEvaluationSummary, got {type(item).__name__}")
    target_q = trials[0].target_quantile
    if any(not math.isclose(t.target_quantile, target_q, rel_tol=0.0, abs_tol=1e-12) for t in trials[1:]):
        raise ValueError("All trial summaries must share the same target_quantile")
    sla_pct = (
        target_q * 100.0 if sla_target_coverage_pct is None
        else require_finite_float(sla_target_coverage_pct, "sla_target_coverage_pct")
    )
    sla_pass_count = sum(1 for t in trials if t.coverage_pct is not None and t.coverage_pct >= sla_pct)
    quantiles = {
        field: _compute_metric_quantiles([getattr(t, field) for t in trials])
        for field in _DISTRIBUTION_METRIC_FIELDS
    }
    return TrialDistributionSummary(
        trial_count=len(trials), target_quantile=target_q,
        sla_target_coverage_pct=sla_pct, sla_pass_count=sla_pass_count, **quantiles,
    )


__all__ = [
    "BacktestEvaluationSummary", "CANONICAL_TARGET_QUANTILE", "ComputeCost", "EvaluatedSlot",
    "MetricQuantiles", "MetricRegistry", "ScoringMetric", "TrialDistributionSummary",
    "aggregate_trial_summaries", "default_metric_registry", "evaluate_slots",
    "pinball_loss", "summarize_backtest_slots",
]
