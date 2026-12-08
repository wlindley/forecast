"""Pure-Python in-memory `ContextLoader` implementation for unit tests and sliding backtests.

User docs:
    Build immutable `InMemorySeriesData` records and pass them to
    `InMemoryContextLoader(records, default_keys=...)` to implement the
    `ContextLoader` interface with zero DuckDB or filesystem dependencies.

Maintainer docs:
    Depends only on stdlib, `forecast_data.models`, `forecasting.models`, and
    `forecasting.base`. Uses `bisect` over validated ascending timestamps so
    repeated point-in-time window slices run in O(log N + K) time.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from typing import TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from forecast_data.models import validate_5m_timestamp, validate_identifier, validate_source_id
from forecasting.base import ContextLoader, history_window_bounds
from forecasting.models import (
    CovariatePoint,
    ForecastContext,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)

_TPoint = TypeVar("_TPoint", HistoryPoint, CovariatePoint)
_GET_TS = attrgetter("timestamp_utc")
_GET_CANONICAL_ID = attrgetter("canonical_id")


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


class InMemoryContextLoader(ContextLoader):
    """Point-in-time `ContextLoader` backed by immutable in-memory series records."""

    def __init__(
        self,
        records: Sequence[InMemorySeriesData],
        *,
        default_keys: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        self._records: dict[SeriesRef, InMemorySeriesData] = {}
        for rec in records:
            if rec.series in self._records:
                raise ValueError(f"Duplicate series record: {rec.series.canonical_id!r}")
            self._records[rec.series] = rec
        self._default_keys = dict(default_keys or {})

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        if not isinstance(ref, SeriesRef):
            raise TypeError(f"ref must be SeriesRef, got {type(ref).__name__}")
        resolved = ref
        if ref.key is None and (ref.source, ref.level) in self._default_keys:
            resolved = SeriesRef(ref.source, ref.level, key=self._default_keys[(ref.source, ref.level)])
        if resolved not in self._records:
            raise ValueError(f"Unknown series: {resolved.canonical_id!r}")
        return resolved

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        validate_source_id(source)
        validate_identifier(level, "level")
        if cohort_before_utc is not None:
            if level != "fixed_cohort":
                raise ValueError(f"cohort_before_utc is only valid for fixed_cohort, got {level!r}")
            validate_5m_timestamp(cohort_before_utc)
        matches = [
            ref for ref in self._records
            if ref.source == source and ref.level == level
            and (cohort_before_utc is None or ref.cohort_before_utc == cohort_before_utc)
        ]
        return tuple(sorted(matches, key=_GET_CANONICAL_ID))

    def _slice_history(
        self, rec: InMemorySeriesData, as_of_utc: int, lookback_seconds: int,
        covariates: tuple[str, ...], *, strict_covariates: bool,
    ) -> SeriesHistory:
        start_utc, end_utc = history_window_bounds(as_of_utc, lookback_seconds)
        cov_map = rec.covariate_map
        sliced_covs: list[tuple[str, tuple[CovariatePoint, ...]]] = []
        for cov in covariates:
            if strict_covariates and cov not in cov_map:
                raise ValueError(f"Unsupported covariate {cov!r} for {rec.series.canonical_id!r}")
            sliced_covs.append((cov, _slice_window(cov_map.get(cov, ()), start_utc, end_utc)))
        return SeriesHistory(
            rec.series, start_utc, as_of_utc, _slice_window(rec.points, start_utc, end_utc), tuple(sliced_covs)
        )

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
        if not isinstance(history_spec, HistorySpec):
            raise TypeError(f"history_spec must be HistorySpec, got {type(history_spec).__name__}")
        resolved = self.resolve_series(series)
        rec = self._records[resolved]
        target = self._slice_history(
            rec, as_of_utc, history_spec.lookback_seconds, history_spec.covariates, strict_covariates=True
        )
        child_lb = history_spec.effective_children_lookback_seconds
        children = (
            tuple(
                self._slice_history(c, as_of_utc, child_lb, history_spec.covariates, strict_covariates=False)
                for c in rec.children
            )
            if history_spec.include_children and resolved.level != "entity" and child_lb > 0
            else ()
        )
        return ForecastContext(resolved, as_of_utc, rec.timezone, target, children=children, cohort_size=rec.cohort_size)

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        resolved = self.resolve_series(series)
        validate_5m_timestamp(target_utc)
        pts = self._records[resolved].points
        idx = bisect_left(pts, target_utc, key=_GET_TS)
        return pts[idx] if idx < len(pts) and pts[idx].timestamp_utc == target_utc else None
