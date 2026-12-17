from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from forecast_data import INTERVAL_SECONDS
from forecasting.models import ForecastContext, ForecastRequest, HistoryPoint

_UPPER_TAIL_ANCHOR = 0.90
_LOWER_TAIL_ANCHOR = 0.10


@dataclass(frozen=True, slots=True)
class PreparedFlowStateGrid:

    values: NDArray[np.float64]
    valid_steps: int
    interpolated_steps: int
    staleness_seconds: int
    effective_horizon_steps: int
    scale_entities: int | None


def _collect_valid_window(
    context: ForecastContext,
    request: ForecastRequest,
    *,
    context_steps: int,
    min_valid_steps: int,
    max_staleness_seconds: int,
) -> tuple[list[HistoryPoint], int] | None:
    as_of = context.as_of_utc
    valid = [pt for pt in context.target.points if pt.load_kw is not None and pt.timestamp_utc <= as_of]
    if not valid:
        return None
    latest = valid[-1]
    staleness = request.origin_utc - latest.timestamp_utc
    if staleness < 0 or staleness > max_staleness_seconds:
        return None
    min_ts = latest.timestamp_utc - (context_steps - 1) * INTERVAL_SECONDS
    window = [pt for pt in valid if pt.timestamp_utc >= min_ts]
    if len(window) < min_valid_steps:
        return None
    return window, staleness


def _passes_gap_and_missing_limits(
    window: list[HistoryPoint],
    origin_utc: int,
    *,
    max_gap_steps: int,
    max_missing_fraction: float,
) -> bool:
    for prev, curr in zip(window, window[1:]):
        gap = (curr.timestamp_utc - prev.timestamp_utc) // INTERVAL_SECONDS - 1
        if gap > max_gap_steps:
            return False
    span_steps = (origin_utc - window[0].timestamp_utc) // INTERVAL_SECONDS + 1
    missing_fraction = (span_steps - len(window)) / span_steps
    return missing_fraction <= max_missing_fraction


def _build_dense_values(
    window: list[HistoryPoint],
    *,
    start_ts: int,
    grid_steps: int,
    normalize_by_active_entities: bool,
) -> tuple[NDArray[np.float64], int | None]:
    if normalize_by_active_entities:
        scale_entities: int | None = window[-1].active_entities
        valid_vals = np.array([pt.load_kw / pt.active_entities for pt in window if pt.load_kw is not None], dtype=np.float64)
    else:
        scale_entities = None
        valid_vals = np.array([pt.load_kw for pt in window if pt.load_kw is not None], dtype=np.float64)
    if len(window) == grid_steps:
        return valid_vals, scale_entities
    idx = np.array([(pt.timestamp_utc - start_ts) // INTERVAL_SECONDS for pt in window], dtype=np.float64)
    return np.interp(np.arange(grid_steps, dtype=np.float64), idx, valid_vals), scale_entities


def prepare_flowstate_grid(
    context: ForecastContext, request: ForecastRequest, *,
    context_steps: int, min_valid_steps: int, max_staleness_seconds: int,
    max_gap_steps: int, max_missing_fraction: float, normalize_by_active_entities: bool,
) -> PreparedFlowStateGrid | None:
    collected = _collect_valid_window(
        context, request, context_steps=context_steps,
        min_valid_steps=min_valid_steps, max_staleness_seconds=max_staleness_seconds,
    )
    if collected is None:
        return None
    window, staleness = collected
    if not _passes_gap_and_missing_limits(
        window, request.origin_utc, max_gap_steps=max_gap_steps, max_missing_fraction=max_missing_fraction
    ):
        return None
    start_ts, end_ts = window[0].timestamp_utc, window[-1].timestamp_utc
    grid_steps = (end_ts - start_ts) // INTERVAL_SECONDS + 1
    dense, scale_entities = _build_dense_values(
        window, start_ts=start_ts, grid_steps=grid_steps, normalize_by_active_entities=normalize_by_active_entities
    )
    return PreparedFlowStateGrid(
        dense, len(window), grid_steps - len(window), staleness,
        (request.target_utc - end_ts) // INTERVAL_SECONDS, scale_entities,
    )


def _validate_and_sort_quantiles(
    levels: tuple[float, ...], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if len(levels) < 3 or values.ndim != 1 or values.shape[0] != len(levels):
        raise ValueError(f"Mismatched quantile curve: len(levels)={len(levels)}, shape={values.shape!r}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Quantile values must all be finite")
    if not all(0.0 < q < 1.0 for q in levels) or not all(a < b for a, b in zip(levels, levels[1:])):
        raise ValueError(f"Quantile levels must be strictly ascending in (0, 1), got {levels!r}")
    if levels[0] > _LOWER_TAIL_ANCHOR or levels[-1] < _UPPER_TAIL_ANCHOR:
        raise ValueError(f"Quantile levels must span [{_LOWER_TAIL_ANCHOR}, {_UPPER_TAIL_ANCHOR}], got {levels!r}")
    return np.asarray(levels, dtype=np.float64), np.sort(values.astype(np.float64, copy=False))


def _extrapolate_upper_tail(q50: float, q_hi: float, hi_level: float, target_quantile: float, tail_df: float) -> float:
    t_hi = float(student_t.ppf(hi_level, tail_df))
    tq = float(student_t.ppf(target_quantile, tail_df))
    sigma = max(0.0, q_hi - q50) / t_hi
    return q_hi + sigma * (tq - t_hi)


def _extrapolate_lower_tail(q_lo: float, q50: float, lo_level: float, target_quantile: float, tail_df: float) -> float:
    t_hi = float(student_t.ppf(1.0 - lo_level, tail_df))
    tq = float(student_t.ppf(1.0 - target_quantile, tail_df))
    sigma = max(0.0, q50 - q_lo) / t_hi
    return q_lo - sigma * (tq - t_hi)


def extract_target_quantile(
    levels: tuple[float, ...],
    values: NDArray[np.float64],
    *,
    target_quantile: float,
    tail_df: float,
) -> tuple[float, bool]:
    lvls, sorted_vals = _validate_and_sort_quantiles(levels, values)
    lo_level, hi_level = float(lvls[0]), float(lvls[-1])
    if lo_level <= target_quantile <= hi_level:
        return float(np.interp(target_quantile, lvls, sorted_vals)), False
    q50 = float(np.interp(0.50, lvls, sorted_vals))
    if target_quantile > hi_level:
        return _extrapolate_upper_tail(q50, float(sorted_vals[-1]), hi_level, target_quantile, tail_df), True
    return _extrapolate_lower_tail(float(sorted_vals[0]), q50, lo_level, target_quantile, tail_df), True
