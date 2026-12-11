"""Boundary tests for `backtesting.staging`."""
from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS, DuckDbParquetStore
from forecast_data.models import Observation, Quality
from forecasting import (
    ContextLoader,
    CovariatePoint,
    DuckDbContextLoader,
    ForecastContext,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemorySeriesData,
    SeriesRef,
)

from backtesting.specs import PACIFIC_TZ_NAME, CalendarFilter, HistorySubset, WalkForwardPolicy
from backtesting.splitter import build_folds
from backtesting.staging import (
    StagedWindow,
    StagingConfig,
    compute_top_peak_days_pacific,
    iter_staged_chunks,
    open_bounded_duckdb_loader,
    stage_window_from_loader,
)

_PACIFIC_TZ = ZoneInfo(PACIFIC_TZ_NAME)
T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (5-minute aligned)


class _CountingContextLoader(ContextLoader):
    """Thin delegating wrapper that counts `load_context` and `load_actual` calls."""

    def __init__(self, inner: ContextLoader) -> None:
        self._inner = inner
        self.load_context_calls: list[tuple[SeriesRef, int, HistorySpec]] = []
        self.load_actual_calls: int = 0

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        return self._inner.resolve_series(ref)

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        return self._inner.list_series(source, level, cohort_before_utc=cohort_before_utc)

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
        self.load_context_calls.append((series, as_of_utc, history_spec))
        return self._inner.load_context(series, as_of_utc, history_spec)

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        self.load_actual_calls += 1
        return self._inner.load_actual(series, target_utc)


def _make_series_loader(
    start_utc: int,
    steps: int,
    *,
    series: SeriesRef | None = None,
    default_keys: dict[tuple[str, str], str] | None = None,
    with_covariates: bool = False,
    with_children: bool = False,
    cohort_size: int | None = None,
) -> InMemoryContextLoader:
    ref = series or SeriesRef("nz_emi", "fleet_total")
    pts = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 100.0 + float(i), 2) for i in range(steps))
    covs = (
        (("temp_c", tuple(CovariatePoint(start_utc + i * INTERVAL_SECONDS, 15.0 + 0.1 * i) for i in range(steps))),)
        if with_covariates
        else ()
    )
    children = (
        (
            InMemorySeriesData(
                SeriesRef(ref.source, "entity", key="e1"),
                "UTC",
                points=tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 40.0 + float(i), 1) for i in range(steps)),
                covariates=covs,
            ),
            InMemorySeriesData(
                SeriesRef(ref.source, "entity", key="e2"),
                "UTC",
                points=tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 60.0, 1) for i in range(steps)),
                covariates=covs,
            ),
        )
        if with_children
        else ()
    )
    rec = InMemorySeriesData(ref, "UTC", points=pts, covariates=covs, children=children, cohort_size=cohort_size)
    return InMemoryContextLoader([rec], default_keys=default_keys)


class StagingValidationTest(unittest.TestCase):
    def test_staging_config_defaults_and_validation(self) -> None:
        default_cfg = StagingConfig()
        self.assertEqual(default_cfg.chunk_seconds, 14 * 86400)
        self.assertEqual(default_cfg.duckdb_threads, 1)
        self.assertEqual(default_cfg.duckdb_memory_limit_mb, 256)
        self.assertEqual(StagingConfig(chunk_seconds=300, duckdb_threads=2, duckdb_memory_limit_mb=64).duckdb_memory_limit_mb, 64)
        for kwargs in (
            {"chunk_seconds": 0},
            {"chunk_seconds": 301},
            {"chunk_seconds": True},
            {"duckdb_threads": 0},
            {"duckdb_threads": True},
            {"duckdb_memory_limit_mb": 63},
            {"duckdb_memory_limit_mb": True},
        ):
            with self.assertRaises(ValueError):
                StagingConfig(**kwargs)

    def test_staged_window_validation(self) -> None:
        loader = _make_series_loader(T0, 4)
        win = StagedWindow(T0, T0 + 600, loader)
        self.assertEqual(win.duration_seconds, 600)
        with self.assertRaises(ValueError):
            StagedWindow(T0, T0, loader)
        with self.assertRaises(ValueError):
            StagedWindow(T0 + 1, T0 + 600, loader)
        with self.assertRaises(TypeError):
            StagedWindow(T0, T0 + 600, object())  # type: ignore[arg-type]


class WindowAndChunkStagingTest(unittest.TestCase):
    def test_stage_window_single_call_preserves_default_keys_covariates_children_and_cohort(self) -> None:
        resolved = SeriesRef("nz_emi", "island", key="NZ")
        alias = SeriesRef("nz_emi", "island")
        inner = _make_series_loader(
            T0, 20, series=resolved, default_keys={("nz_emi", "island"): "NZ"},
            with_covariates=True, with_children=True,
        )
        counter = _CountingContextLoader(inner)
        staged = stage_window_from_loader(
            counter,
            alias,
            window_start_utc=T0 + 6 * INTERVAL_SECONDS,
            window_end_utc=T0 + 12 * INTERVAL_SECONDS,
            max_lookback_seconds=4 * INTERVAL_SECONDS,
            covariates=("temp_c",),
            include_children=True,
            children_lookback_seconds=2 * INTERVAL_SECONDS,
        )
        self.assertEqual(len(counter.load_context_calls), 1)
        self.assertEqual(counter.load_actual_calls, 0)
        self.assertEqual(staged.resolve_series(alias), resolved)
        origin = T0 + 6 * INTERVAL_SECONDS
        ctx_alias = staged.load_context(
            alias, origin, HistorySpec(4 * INTERVAL_SECONDS, covariates=("temp_c",), include_children=True, children_lookback_seconds=2 * INTERVAL_SECONDS)
        )
        ctx_resolved = staged.load_context(
            resolved, origin, HistorySpec(4 * INTERVAL_SECONDS, covariates=("temp_c",), include_children=True, children_lookback_seconds=2 * INTERVAL_SECONDS)
        )
        self.assertEqual(ctx_alias, ctx_resolved)
        self.assertEqual(len(ctx_alias.target.points), 4)
        self.assertEqual(len(ctx_alias.target.covariate("temp_c")), 4)
        self.assertEqual(len(ctx_alias.children), 2)
        self.assertEqual(len(ctx_alias.children[0].points), 2)

        # Clamping near epoch 0, children_lookback_seconds=0, and cohort_size preservation
        staged_no_child = stage_window_from_loader(
            inner, resolved, window_start_utc=T0 + 6 * INTERVAL_SECONDS, window_end_utc=T0 + 8 * INTERVAL_SECONDS,
            max_lookback_seconds=2 * INTERVAL_SECONDS, include_children=True, children_lookback_seconds=0,
        )
        self.assertEqual(
            staged_no_child.load_context(resolved, T0 + 6 * INTERVAL_SECONDS, HistorySpec(600, include_children=True)).children,
            (),
        )
        cohort_ref = SeriesRef("nz_emi", "fixed_cohort", cohort_before_utc=600)
        cohort_loader = _make_series_loader(0, 6, series=cohort_ref, cohort_size=17)
        staged_zero = stage_window_from_loader(
            cohort_loader, cohort_ref, window_start_utc=300, window_end_utc=600, max_lookback_seconds=3600
        )
        ctx_zero = staged_zero.load_context(cohort_ref, 600, HistorySpec(900))
        self.assertEqual(ctx_zero.cohort_size, 17)
        self.assertEqual([p.timestamp_utc for p in ctx_zero.target.points], [0, 300, 600])



if __name__ == "__main__":
    unittest.main()
