"""Canonical asymmetric pinball loss objective and trailing-window diagnostics.

User docs:
    Call `pinball_loss(predicted_kw, actual_kw, quantile=0.999)` for the
    canonical 999:1 shortfall-to-excess objective score, `evaluate_slots(...)`
    to pair realized 5-minute actuals with persisted or in-memory forecasts,
    `summarize_window(...)` for one trailing `(start_utc, end_utc]` window, and
    `compute_trailing_windows(...)` for the canonical `1h`, `24h`, and `30d`
    summaries normalized by trailing 30-day mean actual load.

Maintainer docs:
    Pure computation module depending only on `forecast_common.validation`,
    `forecast_data`, `forecasting.boundaries.stores`, `forecasting.canonical`,
    and `forecasting.models`. Reused directly by both live status snapshots and
    backtesting metrics. Derived fields (`covered`, `abstained`, `pinball_kw`,
    `coverage_pct`, `normalized_pinball_pct`, etc.) are computed via properties
    so invalid aggregate states are unrepresentable.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp
from forecasting.boundaries.stores import IssuedForecastRecord, validate_forecaster_id
from forecasting.canonical import CANONICAL_HORIZON_SECONDS, CANONICAL_TARGET_QUANTILE
from forecasting.models import Forecast, require_aligned_span, require_quantile

TRAILING_WINDOWS: Final[tuple[tuple[str, int], ...]] = (
    ("1h", 3600),
    ("24h", 86400),
    ("30d", 30 * 86400),
)
ForecastInput = IssuedForecastRecord | Forecast | float | int | None


def pinball_loss(
    predicted_kw: float,
    actual_kw: float,
    *,
    quantile: float = CANONICAL_TARGET_QUANTILE,
) -> float:
    """Compute asymmetric pinball loss `L_q(pred, actual)` in kW (lower is better)."""
    pred = require_finite_float(predicted_kw, "predicted_kw")
    actual = require_finite_float(actual_kw, "actual_kw")
    q = require_quantile(quantile, "quantile")
    diff = actual - pred
    if diff > 0.0:
        return q * diff
    if diff < 0.0:
        return (1.0 - q) * (-diff)
    return 0.0


def _require_non_neg_finite(value: object, field_name: str) -> float:
    num = require_finite_float(value, field_name)
    if num < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {num!r}")
    return num


@dataclass(frozen=True, slots=True)
class EvaluatedSlot:
    """Single 5-minute `(actual, forecast)` pair with derived loss and coverage properties."""

    target_utc: int
    origin_utc: int
    actual_kw: float | None
    predicted_kw: float | None
    forecaster_id: str | None = None
    quantile: float = CANONICAL_TARGET_QUANTILE

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.target_utc)
        validate_5m_timestamp(self.origin_utc)
        if self.origin_utc >= self.target_utc:
            raise ValueError(f"origin_utc ({self.origin_utc}) must be < target_utc ({self.target_utc})")
        if self.actual_kw is not None:
            object.__setattr__(self, "actual_kw", require_finite_float(self.actual_kw, "actual_kw"))
        if self.predicted_kw is not None:
            object.__setattr__(self, "predicted_kw", require_finite_float(self.predicted_kw, "predicted_kw"))
        if self.forecaster_id is not None:
            validate_forecaster_id(self.forecaster_id)
        object.__setattr__(self, "quantile", require_quantile(self.quantile, "quantile"))

    @property
    def scored(self) -> bool:
        return self.actual_kw is not None

    @property
    def evaluated(self) -> bool:
        return self.actual_kw is not None and self.predicted_kw is not None

    @property
    def abstained(self) -> bool:
        return self.actual_kw is not None and self.predicted_kw is None

    @property
    def covered(self) -> bool | None:
        if self.actual_kw is None:
            return None
        if self.predicted_kw is None:
            return False
        return self.predicted_kw >= self.actual_kw

    @property
    def is_exceedance(self) -> bool:
        return self.actual_kw is not None and self.predicted_kw is not None and self.predicted_kw < self.actual_kw

    @property
    def shortfall_kw(self) -> float | None:
        if self.actual_kw is None or self.predicted_kw is None:
            return None
        return max(0.0, self.actual_kw - self.predicted_kw)

    @property
    def excess_kw(self) -> float | None:
        if self.actual_kw is None or self.predicted_kw is None:
            return None
        return max(0.0, self.predicted_kw - self.actual_kw)

    @property
    def pinball_kw(self) -> float | None:
        if self.actual_kw is None or self.predicted_kw is None:
            return None
        return pinball_loss(self.predicted_kw, self.actual_kw, quantile=self.quantile)


@dataclass(frozen=True)
class WindowScoreSummary:
    """Exact 5-minute aggregate objective and coverage metrics for one trailing window."""

    window_key: str
    window_seconds: int
    start_utc: int
    end_utc: int
    evaluated_slots: int
    abstained_slots: int
    covered_slots: int
    mean_pinball_kw: float | None
    mean_excess_kw: float | None
    max_shortfall_kw: float | None
    mean_actual_kw: float | None
    reference_mean_actual_kw: float | None = None

    def __post_init__(self) -> None:
        require_non_empty_str(self.window_key, "window_key", trimmed=True)
        require_aligned_span(self.window_seconds, "window_seconds", allow_zero=False)
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.end_utc)
        if self.end_utc - self.start_utc != self.window_seconds:
            raise ValueError("end_utc - start_utc must equal window_seconds")
        require_non_neg_int(self.evaluated_slots, "evaluated_slots")
        require_non_neg_int(self.abstained_slots, "abstained_slots")
        require_non_neg_int(self.covered_slots, "covered_slots")
        if self.covered_slots > self.evaluated_slots:
            raise ValueError("covered_slots cannot exceed evaluated_slots")
        if self.scored_slots > self.total_slots:
            raise ValueError("scored_slots cannot exceed total_slots")
        self._validate_means()

    def _validate_means(self) -> None:
        eval_fields = (
            ("mean_pinball_kw", self.mean_pinball_kw),
            ("mean_excess_kw", self.mean_excess_kw),
            ("max_shortfall_kw", self.max_shortfall_kw),
        )
        for name, val in eval_fields:
            if self.evaluated_slots == 0:
                if val is not None:
                    raise ValueError(f"{name} must be None when evaluated_slots == 0")
            else:
                if val is None:
                    raise ValueError(f"{name} is required when evaluated_slots > 0")
                object.__setattr__(self, name, _require_non_neg_finite(val, name))
        if self.scored_slots == 0 and self.mean_actual_kw is not None:
            raise ValueError("mean_actual_kw must be None when scored_slots == 0")
        if self.scored_slots > 0:
            if self.mean_actual_kw is None:
                raise ValueError("mean_actual_kw is required when scored_slots > 0")
            object.__setattr__(self, "mean_actual_kw", require_finite_float(self.mean_actual_kw, "mean_actual_kw"))
        if self.reference_mean_actual_kw is not None:
            object.__setattr__(
                self, "reference_mean_actual_kw",
                require_finite_float(self.reference_mean_actual_kw, "reference_mean_actual_kw"),
            )

    @property
    def total_slots(self) -> int:
        return self.window_seconds // INTERVAL_SECONDS

    @property
    def scored_slots(self) -> int:
        return self.evaluated_slots + self.abstained_slots

    @property
    def missing_actual_slots(self) -> int:
        return self.total_slots - self.scored_slots

    @property
    def exceedance_count(self) -> int:
        return self.evaluated_slots - self.covered_slots

    @property
    def coverage_pct(self) -> float | None:
        return None if self.scored_slots == 0 else (self.covered_slots / self.scored_slots) * 100.0

    @property
    def abstention_rate_pct(self) -> float | None:
        return None if self.scored_slots == 0 else (self.abstained_slots / self.scored_slots) * 100.0

    @property
    def normalized_pinball_pct(self) -> float | None:
        if self.mean_pinball_kw is None or self.reference_mean_actual_kw is None or self.reference_mean_actual_kw <= 0.0:
            return None
        return (self.mean_pinball_kw / self.reference_mean_actual_kw) * 100.0

    @property
    def mean_excess_pct(self) -> float | None:
        if self.mean_excess_kw is None or self.reference_mean_actual_kw is None or self.reference_mean_actual_kw <= 0.0:
            return None
        return (self.mean_excess_kw / self.reference_mean_actual_kw) * 100.0

    def to_dict(self) -> dict[str, object]:
        return {
            "window_key": self.window_key, "window_seconds": self.window_seconds,
            "start_utc": self.start_utc, "end_utc": self.end_utc,
            "total_slots": self.total_slots, "scored_slots": self.scored_slots,
            "evaluated_slots": self.evaluated_slots, "abstained_slots": self.abstained_slots,
            "missing_actual_slots": self.missing_actual_slots, "covered_slots": self.covered_slots,
            "exceedance_count": self.exceedance_count, "coverage_pct": self.coverage_pct,
            "abstention_rate_pct": self.abstention_rate_pct, "mean_pinball_kw": self.mean_pinball_kw,
            "normalized_pinball_pct": self.normalized_pinball_pct, "mean_excess_kw": self.mean_excess_kw,
            "mean_excess_pct": self.mean_excess_pct, "max_shortfall_kw": self.max_shortfall_kw,
            "mean_actual_kw": self.mean_actual_kw, "reference_mean_actual_kw": self.reference_mean_actual_kw,
        }


def _extract_forecast(
    entry: ForecastInput, target_utc: int, horizon_seconds: int
) -> tuple[int, float | None, str | None]:
    if entry is None:
        return target_utc - horizon_seconds, None, None
    if isinstance(entry, IssuedForecastRecord):
        if entry.target_utc != target_utc:
            raise ValueError(f"IssuedForecastRecord.target_utc ({entry.target_utc}) != {target_utc}")
        return entry.origin_utc, entry.predicted_kw, entry.forecaster_id
    if isinstance(entry, Forecast):
        if entry.target_utc != target_utc:
            raise ValueError(f"Forecast.target_utc ({entry.target_utc}) != {target_utc}")
        return entry.origin_utc, entry.predicted_kw, f"{entry.model_name}@{entry.model_version}"
    if isinstance(entry, (int, float)) and not isinstance(entry, bool):
        return target_utc - horizon_seconds, require_finite_float(entry, "predicted_kw"), None
    raise TypeError(f"Unsupported forecast entry type at {target_utc}: {type(entry).__name__}")


def evaluate_slots(
    target_timestamps: Sequence[int],
    actuals_by_ts: Mapping[int, float | None],
    forecasts_by_target_ts: Mapping[int, ForecastInput],
    *,
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
    quantile: float = CANONICAL_TARGET_QUANTILE,
) -> tuple[EvaluatedSlot, ...]:
    """Pair ascending 5m `target_timestamps` with actuals and forecasts into `EvaluatedSlot`s."""
    horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    q = require_quantile(quantile, "quantile")
    prev_ts: int | None = None
    out: list[EvaluatedSlot] = []
    for ts in target_timestamps:
        validate_5m_timestamp(ts)
        if prev_ts is not None and ts <= prev_ts:
            raise ValueError(f"target_timestamps must be strictly ascending: {prev_ts} -> {ts}")
        if ts < horizon:
            raise ValueError(f"target_utc ({ts}) must be >= horizon_seconds ({horizon})")
        prev_ts = ts
        origin_utc, pred_kw, fc_id = _extract_forecast(forecasts_by_target_ts.get(ts), ts, horizon)
        out.append(EvaluatedSlot(ts, origin_utc, actuals_by_ts.get(ts), pred_kw, fc_id, q))
    return tuple(out)


def _collect_window_slots(
    slots: Sequence[EvaluatedSlot], start: int, end: int, window_key: str
) -> list[EvaluatedSlot]:
    seen: set[int] = set()
    in_window: list[EvaluatedSlot] = []
    for slot in slots:
        if not (start < slot.target_utc <= end):
            continue
        if slot.target_utc in seen:
            raise ValueError(f"Duplicate slot target_utc {slot.target_utc} in window {window_key!r}")
        seen.add(slot.target_utc)
        in_window.append(slot)
    return in_window


def summarize_window(
    slots: Sequence[EvaluatedSlot],
    *,
    window_key: str,
    window_seconds: int,
    end_utc: int,
    reference_mean_actual_kw: float | None = None,
) -> WindowScoreSummary:
    """Summarize exact 5-minute metrics over `(end_utc - window_seconds, end_utc]`."""
    span = require_aligned_span(window_seconds, "window_seconds", allow_zero=False)
    end = validate_5m_timestamp(end_utc)
    if end < span:
        raise ValueError(f"end_utc ({end}) must be >= window_seconds ({span})")
    start = end - span
    in_window = _collect_window_slots(slots, start, end, window_key)
    scored_slots = [s for s in in_window if s.actual_kw is not None]
    eval_slots = [s for s in scored_slots if s.predicted_kw is not None]
    evaluated = len(eval_slots)
    abstained = len(scored_slots) - evaluated
    covered = sum(1 for s in eval_slots if s.covered is True)
    return WindowScoreSummary(
        window_key=window_key, window_seconds=span, start_utc=start, end_utc=end,
        evaluated_slots=evaluated, abstained_slots=abstained, covered_slots=covered,
        mean_pinball_kw=(sum(s.pinball_kw or 0.0 for s in eval_slots) / evaluated) if evaluated else None,
        mean_excess_kw=(sum(s.excess_kw or 0.0 for s in eval_slots) / evaluated) if evaluated else None,
        max_shortfall_kw=max((s.shortfall_kw or 0.0 for s in eval_slots), default=None),
        mean_actual_kw=(sum(s.actual_kw or 0.0 for s in scored_slots) / len(scored_slots)) if scored_slots else None,
        reference_mean_actual_kw=reference_mean_actual_kw,
    )


def compute_trailing_windows(
    slots: Sequence[EvaluatedSlot],
    *,
    end_utc: int,
) -> dict[str, WindowScoreSummary]:
    """Compute canonical `1h`, `24h`, and `30d` summaries normalized by trailing 30d mean load."""
    ref_mean = summarize_window(slots, window_key="30d", window_seconds=30 * 86400, end_utc=end_utc).mean_actual_kw
    return {
        key: summarize_window(slots, window_key=key, window_seconds=secs, end_utc=end_utc, reference_mean_actual_kw=ref_mean)
        for key, secs in TRAILING_WINDOWS
    }
