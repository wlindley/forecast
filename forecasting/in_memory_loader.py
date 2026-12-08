"""Pure-Python in-memory `ContextLoader` implementation for unit tests and sliding backtests.

User docs:
    Build immutable `InMemorySeriesData` records and pass them to
    `InMemoryContextLoader(records, default_keys=...)` to satisfy the
    `ContextLoader` protocol with zero DuckDB or filesystem dependencies.

Maintainer docs:
    Depends only on stdlib, `forecast_data.models`, `forecasting.models`, and
    `forecasting.base`. Uses `bisect` over validated ascending timestamps so
    repeated point-in-time window slices run in O(log N + K) time.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from operator import attrgetter
from typing import TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from forecast_data.models import validate_identifier
from forecasting.models import CovariatePoint, HistoryPoint, SeriesRef

_TPoint = TypeVar("_TPoint", HistoryPoint, CovariatePoint)
_GET_TS = attrgetter("timestamp_utc")


def _validate_ascending(items: tuple[_TPoint, ...], expected: type[_TPoint], name: str) -> None:
    if not isinstance(items, tuple):
        raise ValueError(f"{name} must be a tuple")
    prev: int | None = None
    for item in items:
        if not isinstance(item, expected):
            raise ValueError(f"{name} elements must be {expected.__name__}, got {item!r}")
        if prev is not None and item.timestamp_utc <= prev:
            raise ValueError(f"{name} timestamps must be strictly ascending: {prev} -> {item.timestamp_utc}")
        prev = item.timestamp_utc


def _slice_window(items: tuple[_TPoint, ...], start_utc: int, end_utc: int) -> tuple[_TPoint, ...]:
    if start_utc >= end_utc or not items:
        return ()
    lo = bisect_left(items, start_utc, key=_GET_TS)
    hi = bisect_left(items, end_utc, key=_GET_TS)
    return items[lo:hi]


@dataclass(frozen=True)
class InMemorySeriesData:
    """Immutable full-span history for one series held by `InMemoryContextLoader`."""

    series: SeriesRef
    timezone: str
    points: tuple[HistoryPoint, ...] = ()
    covariates: tuple[tuple[str, tuple[CovariatePoint, ...]], ...] = ()
    children: tuple[InMemorySeriesData, ...] = ()
    cohort_size: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {self.timezone!r}") from exc
        _validate_ascending(self.points, HistoryPoint, "points")
        if self.cohort_size is not None and (
            isinstance(self.cohort_size, bool) or not isinstance(self.cohort_size, int) or self.cohort_size < 0
        ):
            raise ValueError(f"cohort_size must be non-negative int, got {self.cohort_size!r}")
        self._validate_covariates()
        self._validate_children()

    def _validate_covariates(self) -> None:
        seen: set[str] = set()
        for name, cov_pts in self.covariates:
            validate_identifier(name, "covariate")
            if name in seen:
                raise ValueError(f"Duplicate covariate {name!r}")
            seen.add(name)
            _validate_ascending(cov_pts, CovariatePoint, f"covariate {name!r}")

    def _validate_children(self) -> None:
        seen: set[SeriesRef] = set()
        for child in self.children:
            if (
                not isinstance(child, InMemorySeriesData)
                or child.series.level != "entity"
                or child.series.source != self.series.source
            ):
                raise ValueError(f"Invalid child record: {child!r}")
            if child.series in seen:
                raise ValueError(f"Duplicate child series: {child.series!r}")
            seen.add(child.series)

    @property
    def covariate_map(self) -> dict[str, tuple[CovariatePoint, ...]]:
        return dict(self.covariates)
