"""Zero-fit local time-of-day persistence residual quantile baseline and codec.

User docs:
    Construct `PersistenceResidualQuantileForecaster(...)` to anchor on the
    latest valid observation `y_t` (within `max_staleness_seconds`) and add the
    finite-sample-adjusted `target_quantile` of causal `h`-step load changes
    `y[s + h] - y[s]` matched by local time-of-day (`±tod_window_seconds`) and
    optional weekday/weekend day type in `context.timezone`. Persist with
    `PersistenceResidualQuantileCodec` via `ForecasterStore`.

Maintainer docs:
    Depends only on stdlib, `numpy`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`.
    Uses an integer-offset fast path on DST-free spans (with O(1) dense-grid
    verification) and falls back to exact `fold=0`/`fold=1` `ZoneInfo`
    bracketing when a DST transition intersects the lookback window, keeping
    35-day CPU latency `< 0.5 ms/call` with exact DST and wrap-around semantics.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np

from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster, ForecasterCodec, validate_predict_inputs
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    require_aligned_span,
)

MODEL_NAME = "persistence_residual_quantile"
MODEL_VERSION = "1"
FORMAT_VERSION = "1"
DEFAULT_LOOKBACK_SECONDS = 3_024_000  # 35 days
DEFAULT_MAX_STALENESS_SECONDS = 3600
DEFAULT_TOD_WINDOW_SECONDS = 1800
DEFAULT_MIN_SAMPLES = 5
_SECONDS_PER_DAY = 86_400
_HALF_DAY_SECONDS = 43_200
_GET_TS = attrgetter("timestamp_utc")

PARAM_KEYS: frozenset[str] = frozenset({
    "lookback_seconds",
    "max_staleness_seconds",
    "tod_window_seconds",
    "stratify_day_type",
    "min_samples",
    "normalize_by_active_entities",
})

_DeltaPair = tuple[int, float]


@dataclass(frozen=True, slots=True)
class _DeltaQuery:
    tz: ZoneInfo
    target_tod_sec: int
    target_is_weekend: bool
    tod_window_seconds: int
    horizon_seconds: int
    h_steps: int
    normalize: bool


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _day_utc_bracket(
    cur_day: date, target_hms: tuple[int, int, int], w_delta: timedelta, tz: ZoneInfo, min_s: int, max_s: int
) -> tuple[int, int] | None:
    """Return `[lo_utc, hi_utc]` covering all wall-clock times within `±w_delta` on `cur_day`."""
    center = datetime(cur_day.year, cur_day.month, cur_day.day, target_hms[0], target_hms[1], target_hms[2])
    lo_wall, hi_wall = center - w_delta, center + w_delta
    # Evaluate both folds so DST fall-back duplicates and spring-forward gaps never miss valid ticks.
    lo_ts = min(lo_wall.replace(tzinfo=tz, fold=0).timestamp(), lo_wall.replace(tzinfo=tz, fold=1).timestamp())
    hi_ts = max(hi_wall.replace(tzinfo=tz, fold=0).timestamp(), hi_wall.replace(tzinfo=tz, fold=1).timestamp())
    lo_utc, hi_utc = max(min_s, math.floor(lo_ts)), min(max_s, math.ceil(hi_ts))
    return (lo_utc, hi_utc) if lo_utc <= hi_utc else None


def _find_endpoint(
    points: tuple[HistoryPoint, ...], start_idx: int, target_ts: int, h_steps: int
) -> HistoryPoint | None:
    """Locate `pt(s + h)` via O(1) dense probe with bounded binary-search fallback on gaps."""
    n = len(points)
    direct = start_idx + h_steps
    if direct < n and points[direct].timestamp_utc == target_ts:
        return points[direct]
    # Strictly ascending 5m timestamps guarantee target_ts cannot lie past start_idx + h_steps.
    idx = bisect_left(points, target_ts, lo=start_idx + 1, hi=min(direct, n), key=_GET_TS)
    return points[idx] if idx < n and points[idx].timestamp_utc == target_ts else None


def _count_non_overlapping(pairs: Sequence[_DeltaPair], horizon_seconds: int) -> int:
    """Return the maximum count of mutually non-overlapping `[s, s + h)` intervals."""
    # All intervals share identical length `h`, so greedy selection on sorted starts is optimal.
    count, next_free = 0, -1
    for ts, _ in pairs:
        if ts >= next_free:
            count += 1
            next_free = ts + horizon_seconds
    return count


def _append_dst_bracket(
    points: tuple[HistoryPoint, ...],
    lo_idx: int,
    hi_idx: int,
    query: _DeltaQuery,
    all_pairs: list[_DeltaPair],
    typed_pairs: list[_DeltaPair],
) -> None:
    for i in range(lo_idx, hi_idx):
        pt_s = points[i]
        if pt_s.load_kw is None:
            continue
        pt_e = _find_endpoint(points, i, pt_s.timestamp_utc + query.horizon_seconds, query.h_steps)
        if pt_e is None or pt_e.load_kw is None:
            continue
        local_s = datetime.fromtimestamp(pt_s.timestamp_utc, tz=query.tz)
        diff = abs(local_s.hour * 3600 + local_s.minute * 60 + local_s.second - query.target_tod_sec)
        if min(diff, _SECONDS_PER_DAY - diff) > query.tod_window_seconds:
            continue
        delta = (
            (pt_e.load_kw / pt_e.active_entities) - (pt_s.load_kw / pt_s.active_entities)
            if query.normalize
            else pt_e.load_kw - pt_s.load_kw
        )
        pair = (pt_s.timestamp_utc, delta)
        all_pairs.append(pair)
        if (local_s.weekday() >= 5) == query.target_is_weekend:
            typed_pairs.append(pair)


def _collect_tod_deltas(
    points: tuple[HistoryPoint, ...], min_s: int, max_s: int, query: _DeltaQuery
) -> tuple[list[_DeltaPair], list[_DeltaPair]]:
    """Collect causal ToD-matched `(s, delta)` pairs in ascending timestamp order."""
    if not points or max_s < min_s:
        return [], []
    all_pairs: list[_DeltaPair] = []
    typed_pairs: list[_DeltaPair] = []
    cur_day = datetime.fromtimestamp(min_s, tz=query.tz).date() - timedelta(days=1)
    end_day = datetime.fromtimestamp(max_s, tz=query.tz).date() + timedelta(days=1)
    hms = (query.target_tod_sec // 3600, (query.target_tod_sec % 3600) // 60, query.target_tod_sec % 60)
    w_delta, cursor = timedelta(seconds=query.tod_window_seconds), 0
    while cur_day <= end_day:
        bracket = _day_utc_bracket(cur_day, hms, w_delta, query.tz, min_s, max_s)
        cur_day += timedelta(days=1)
        if bracket is None:
            continue
        lo_idx = bisect_left(points, bracket[0], lo=cursor, key=_GET_TS)
        hi_idx = bisect_right(points, bracket[1], lo=lo_idx, key=_GET_TS)
        cursor = hi_idx
        _append_dst_bracket(points, lo_idx, hi_idx, query, all_pairs, typed_pairs)
    return all_pairs, typed_pairs


