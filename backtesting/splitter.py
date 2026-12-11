"""Leak-free walk-forward fold and Pacific-calendar origin splitter.

User docs:
    Call `build_folds(subset, policy, horizon_seconds=..., peak_day_dates_pacific=...)`
    to construct a tuple of validated `BacktestFold` objects for expanding or
    sliding walk-forward evaluation with guaranteed embargo separation and
    DST-safe `America/Los_Angeles` calendar filtering.

Maintainer docs:
    Depends only on stdlib (`dataclasses`, `datetime`, `zoneinfo`),
    `forecast_common.validation`, `forecast_data`, and `backtesting.specs`.
    Zero lookahead is enforced at both construction (`BacktestFold`) and fold
    generation (`train_as_of_utc + effective_embargo <= first_eval_origin_utc`,
    `last_eval_origin_utc + horizon_seconds < subset.end_utc`).
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from forecast_common.validation import require_non_neg_int
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp

from backtesting.specs import PACIFIC_TZ_NAME, CalendarFilter, HistorySubset, WalkForwardPolicy

_PACIFIC_TZ = ZoneInfo(PACIFIC_TZ_NAME)


def _validate_origins(origins: object, eval_start_utc: int, eval_end_utc: int) -> None:
    if not isinstance(origins, tuple) or not origins:
        raise ValueError("origin_timestamps_utc must be a non-empty tuple of 5m-aligned ints")
    prev: int | None = None
    for ts in origins:
        validate_5m_timestamp(ts)
        if ts < eval_start_utc or ts >= eval_end_utc:
            raise ValueError(f"origin {ts} outside [{eval_start_utc}, {eval_end_utc})")
        if prev is not None and ts <= prev:
            raise ValueError(f"origin_timestamps_utc must be strictly ascending: {prev} -> {ts}")
        prev = ts


@dataclass(frozen=True)
class BacktestFold:
    """Single leak-free walk-forward training window and evaluation origin schedule."""

    fold_index: int
    train_start_utc: int
    train_as_of_utc: int
    eval_start_utc: int
    eval_end_utc: int
    origin_timestamps_utc: tuple[int, ...]

    def __post_init__(self) -> None:
        require_non_neg_int(self.fold_index, "fold_index")
        validate_5m_timestamp(self.train_start_utc)
        validate_5m_timestamp(self.train_as_of_utc)
        validate_5m_timestamp(self.eval_start_utc)
        validate_5m_timestamp(self.eval_end_utc)
        if self.train_start_utc > self.train_as_of_utc:
            raise ValueError(f"train_start_utc ({self.train_start_utc}) must be <= train_as_of_utc ({self.train_as_of_utc})")
        if self.train_as_of_utc >= self.eval_start_utc:
            raise ValueError(f"eval_start_utc ({self.eval_start_utc}) must be > train_as_of_utc ({self.train_as_of_utc})")
        if self.eval_start_utc >= self.eval_end_utc:
            raise ValueError(f"eval_start_utc ({self.eval_start_utc}) must be < eval_end_utc ({self.eval_end_utc})")
        _validate_origins(self.origin_timestamps_utc, self.eval_start_utc, self.eval_end_utc)

    @property
    def embargo_seconds(self) -> int:
        return self.eval_start_utc - self.train_as_of_utc

    @property
    def train_window_seconds(self) -> int:
        return self.train_as_of_utc - self.train_start_utc + INTERVAL_SECONDS

    @property
    def origin_count(self) -> int:
        return len(self.origin_timestamps_utc)

    @property
    def first_eval_origin_utc(self) -> int:
        return self.origin_timestamps_utc[0]

    @property
    def last_eval_origin_utc(self) -> int:
        return self.origin_timestamps_utc[-1]


def _validate_peak_days(
    calendar_filter: CalendarFilter | None, peak_day_dates_pacific: frozenset[date] | None
) -> frozenset[date] | None:
    top_k = calendar_filter.top_peak_days if calendar_filter is not None else None
    if top_k is None:
        if peak_day_dates_pacific is not None:
            raise ValueError("peak_day_dates_pacific requires calendar_filter.top_peak_days to be set")
        return None
    if not isinstance(peak_day_dates_pacific, frozenset):
        raise ValueError("peak_day_dates_pacific must be a frozenset[date] when calendar_filter.top_peak_days is set")
    for day in peak_day_dates_pacific:
        if not isinstance(day, date) or isinstance(day, datetime):
            raise ValueError(f"peak_day_dates_pacific elements must be date, got {day!r}")
    if len(peak_day_dates_pacific) > top_k:
        raise ValueError(f"peak_day_dates_pacific has {len(peak_day_dates_pacific)} dates, exceeding top_peak_days={top_k}")
    return peak_day_dates_pacific


def _first_strided_origin(anchor_utc: int, window_start_utc: int, stride_seconds: int) -> int:
    # Keep stride anchored globally at fold 0 so consecutive folds never drift off-cadence.
    offset = (window_start_utc - anchor_utc) % stride_seconds
    return window_start_utc if offset == 0 else window_start_utc + (stride_seconds - offset)


def _filter_origins(
    anchor_utc: int,
    eval_start_utc: int,
    eval_end_utc: int,
    stride_seconds: int,
    calendar_filter: CalendarFilter | None,
    peak_days: frozenset[date] | None,
) -> tuple[int, ...]:
    first = _first_strided_origin(anchor_utc, eval_start_utc, stride_seconds)
    candidates = range(first, eval_end_utc, stride_seconds)
    if calendar_filter is None or calendar_filter.is_empty:
        return tuple(candidates)
    months = frozenset(calendar_filter.months)
    weekdays = frozenset(calendar_filter.weekdays)
    hours = frozenset(calendar_filter.pacific_hours)
    matched: list[int] = []
    for ts in candidates:
        local = datetime.fromtimestamp(ts, tz=_PACIFIC_TZ)
        if months and local.month not in months:
            continue
        if weekdays and local.weekday() not in weekdays:
            continue
        if hours and local.hour not in hours:
            continue
        if peak_days is not None and local.date() not in peak_days:
            continue
        matched.append(ts)
    return tuple(matched)


def _iter_fold_windows(
    subset: HistorySubset, policy: WalkForwardPolicy, embargo_seconds: int, global_eval_end: int
) -> Iterator[tuple[int, int, int, int]]:
    train_as_of = subset.start_utc + policy.initial_train_seconds - INTERVAL_SECONDS
    eval_start = train_as_of + embargo_seconds
    if policy.refit_cadence_seconds is None:
        yield (subset.start_utc, train_as_of, eval_start, global_eval_end)
        return
    cadence = policy.refit_cadence_seconds
    while eval_start < global_eval_end:
        train_start = (
            subset.start_utc
            if policy.window_type == "expanding"
            else train_as_of - policy.initial_train_seconds + INTERVAL_SECONDS
        )
        eval_end = min(eval_start + cadence, global_eval_end)
        yield (train_start, train_as_of, eval_start, eval_end)
        train_as_of += cadence
        eval_start += cadence


def build_folds(
    subset: HistorySubset,
    policy: WalkForwardPolicy,
    *,
    horizon_seconds: int,
    peak_day_dates_pacific: frozenset[date] | None = None,
) -> tuple[BacktestFold, ...]:
    """Build leak-free expanding or sliding `BacktestFold`s over `subset`."""
    if not isinstance(subset, HistorySubset):
        raise TypeError(f"subset must be HistorySubset, got {type(subset).__name__}")
    if not isinstance(policy, WalkForwardPolicy):
        raise TypeError(f"policy must be WalkForwardPolicy, got {type(policy).__name__}")
    embargo = policy.effective_embargo_seconds(horizon_seconds)
    peak_days = _validate_peak_days(subset.calendar_filter, peak_day_dates_pacific)
    global_eval_end = subset.end_utc - horizon_seconds
    anchor_utc = subset.start_utc + policy.initial_train_seconds - INTERVAL_SECONDS + embargo
    if anchor_utc >= global_eval_end:
        raise ValueError(
            f"HistorySubset [{subset.start_utc}, {subset.end_utc}) is too short for "
            f"initial_train={policy.initial_train_seconds}s, embargo={embargo}s, horizon={horizon_seconds}s"
        )
    folds: list[BacktestFold] = []
    for train_start, train_as_of, eval_start, eval_end in _iter_fold_windows(subset, policy, embargo, global_eval_end):
        origins = _filter_origins(
            anchor_utc, eval_start, eval_end, policy.origin_stride_seconds, subset.calendar_filter, peak_days
        )
        if origins:
            folds.append(BacktestFold(len(folds), train_start, train_as_of, eval_start, eval_end, origins))
    if not folds:
        raise ValueError("No evaluation origins matched the subset and calendar filter")
    return tuple(folds)
