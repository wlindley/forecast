"""Canonical asymmetric pinball loss objective and slot-level evaluation.

User docs:
    Call `pinball_loss(predicted_kw, actual_kw, quantile=0.999)` for the
    canonical 999:1 shortfall-to-excess objective score and
    `evaluate_slots(...)` to pair realized 5-minute actuals with persisted or
    in-memory forecasts.

Maintainer docs:
    Pure computation module depending only on `forecast_common.validation`,
    `forecast_data`, `forecasting.boundaries.stores`, `forecasting.canonical`,
    and `forecasting.models`. Reused directly by both live status snapshots and
    backtesting metrics.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forecast_common.validation import require_finite_float
from forecast_data import validate_5m_timestamp
from forecasting.boundaries.stores import IssuedForecastRecord, validate_forecaster_id
from forecasting.canonical import CANONICAL_HORIZON_SECONDS, CANONICAL_TARGET_QUANTILE
from forecasting.models import Forecast, require_aligned_span, require_quantile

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
