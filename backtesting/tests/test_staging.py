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

    def test_stage_window_and_iter_chunks_reject_invalid_arguments(self) -> None:
        loader = _make_series_loader(T0, 10)
        ref = SeriesRef("nz_emi", "fleet_total")
        with self.assertRaises(TypeError):
            stage_window_from_loader(object(), ref, window_start_utc=T0, window_end_utc=T0, max_lookback_seconds=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            stage_window_from_loader(loader, object(), window_start_utc=T0, window_end_utc=T0, max_lookback_seconds=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stage_window_from_loader(loader, ref, window_start_utc=T0 + 300, window_end_utc=T0, max_lookback_seconds=0)
        with self.assertRaises(ValueError):
            stage_window_from_loader(
                loader, ref, window_start_utc=T0, window_end_utc=T0 + 300,
                max_lookback_seconds=600, include_children=False, children_lookback_seconds=300,
            )
        with self.assertRaises(ValueError):
            stage_window_from_loader(
                loader, ref, window_start_utc=T0, window_end_utc=T0 + 300,
                max_lookback_seconds=600, include_children=True, children_lookback_seconds=900,
            )
        # Eager validation on iter_staged_chunks before consuming iterator
        with self.assertRaises(ValueError):
            iter_staged_chunks(loader, ref, eval_start_utc=T0 + 300, eval_end_utc=T0 + 300, horizon_seconds=300, max_lookback_seconds=300)
        with self.assertRaises(ValueError):
            iter_staged_chunks(loader, ref, eval_start_utc=T0, eval_end_utc=T0 + 600, horizon_seconds=0, max_lookback_seconds=300)
        with self.assertRaises(TypeError):
            iter_staged_chunks(
                loader, ref, eval_start_utc=T0, eval_end_utc=T0 + 600,
                horizon_seconds=300, max_lookback_seconds=300, config=object(),  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            compute_top_peak_days_pacific(
                loader, ref, start_utc=T0, end_utc=T0 + 600, top_k=1, config=object()  # type: ignore[arg-type]
            )

    def test_iter_staged_chunks_zero_lookahead_and_right_padded_actuals(self) -> None:
        ref = SeriesRef("nz_emi", "fleet_total")
        horizon = 2 * INTERVAL_SECONDS
        lookback = 3 * INTERVAL_SECONDS
        eval_start = T0 + 4 * INTERVAL_SECONDS
        eval_end = T0 + 14 * INTERVAL_SECONDS  # 10 origins -> 3 chunks of sizes 4, 4, 2
        inner = _make_series_loader(T0, 20, series=ref)
        counter = _CountingContextLoader(inner)
        cfg = StagingConfig(chunk_seconds=4 * INTERVAL_SECONDS)
        chunks = list(
            iter_staged_chunks(
                counter, ref, eval_start_utc=eval_start, eval_end_utc=eval_end,
                horizon_seconds=horizon, max_lookback_seconds=lookback, config=cfg,
            )
        )
        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(counter.load_context_calls), 3)
        self.assertEqual([(c.chunk_start_utc, c.chunk_end_utc) for c in chunks], [
            (eval_start, eval_start + 4 * INTERVAL_SECONDS),
            (eval_start + 4 * INTERVAL_SECONDS, eval_start + 8 * INTERVAL_SECONDS),
            (eval_start + 8 * INTERVAL_SECONDS, eval_end),
        ])
        for chunk in chunks:
            for origin in range(chunk.chunk_start_utc, chunk.chunk_end_utc, INTERVAL_SECONDS):
                ctx = chunk.loader.load_context(ref, origin, HistorySpec(lookback))
                self.assertEqual(len(ctx.target.points), 3)
                self.assertLessEqual(ctx.target.points[-1].timestamp_utc, origin)
                self.assertEqual(ctx.target.points[-1].timestamp_utc, origin)
                actual = chunk.loader.load_actual(ref, origin + horizon)
                self.assertIsNotNone(actual)
                assert actual is not None
                self.assertEqual(actual, inner.load_actual(ref, origin + horizon))


class BoundedDuckDbAndPeakDaysTest(unittest.TestCase):
    def test_open_bounded_duckdb_loader_sets_limits_and_stages_real_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            writer = DuckDbParquetStore(data_dir)
            obs = [
                Observation(T0 + i * INTERVAL_SECONDS, "heatpump", "hp_1", 25.0 + float(i), False, Quality.RECONCILED)
                for i in range(12)
            ]
            writer.write_observations(obs)
            cfg = StagingConfig(chunk_seconds=4 * INTERVAL_SECONDS, duckdb_threads=1, duckdb_memory_limit_mb=128)
            loader = open_bounded_duckdb_loader(data_dir, config=cfg)
            self.assertIsInstance(loader, DuckDbContextLoader)
            backed_store = getattr(loader, "_store")
            self.assertIsInstance(backed_store, DuckDbParquetStore)
            self.assertEqual(backed_store.memory_limit_mb, 128)
            self.assertEqual(backed_store.threads, 1)
            ref = SeriesRef("heatpump", "fleet_total")
            chunks = list(
                iter_staged_chunks(
                    loader, ref, eval_start_utc=T0 + 2 * INTERVAL_SECONDS, eval_end_utc=T0 + 8 * INTERVAL_SECONDS,
                    horizon_seconds=2 * INTERVAL_SECONDS, max_lookback_seconds=2 * INTERVAL_SECONDS, config=cfg,
                )
            )
            self.assertEqual(len(chunks), 2)
            last_origin = chunks[-1].chunk_end_utc - INTERVAL_SECONDS
            actual = chunks[-1].loader.load_actual(ref, last_origin + 2 * INTERVAL_SECONDS)
            self.assertIsNotNone(actual)
            assert actual is not None
            self.assertAlmostEqual(actual.load_kw or 0.0, 25.0 + 9.0)

        with self.assertRaises(TypeError):
            open_bounded_duckdb_loader("/tmp", config=object())  # type: ignore[arg-type]

    def test_compute_top_peak_days_pacific_dst_missing_ties_and_build_folds(self) -> None:
        ref = SeriesRef("nz_emi", "fleet_total")
        # Construct timestamps spanning DST spring-forward (2025-03-09) and fall-back (2025-11-02)
        spring_day_before_late = int(datetime(2025, 3, 9, 7, 30, tzinfo=timezone.utc).timestamp())  # 2025-03-08 23:30 PST
        spring_day_after_jump = int(datetime(2025, 3, 9, 10, 30, tzinfo=timezone.utc).timestamp())   # 2025-03-09 03:30 PDT
        spring_day_missing = int(datetime(2025, 3, 9, 12, 0, tzinfo=timezone.utc).timestamp())       # 2025-03-09 missing
        fall_day_before_late = int(datetime(2025, 11, 2, 6, 30, tzinfo=timezone.utc).timestamp())    # 2025-11-01 23:30 PDT
        fall_day_ambiguous = int(datetime(2025, 11, 2, 9, 30, tzinfo=timezone.utc).timestamp())      # 2025-11-02 01:30 PST
        tie_day_later = int(datetime(2025, 11, 3, 18, 0, tzinfo=timezone.utc).timestamp())           # 2025-11-03 10:00 PST
        pts = (
            HistoryPoint(spring_day_before_late, 500.0, 1),  # 2025-03-08 peak=500 (tie #1, earlier date)
            HistoryPoint(spring_day_after_jump, 450.0, 1),   # 2025-03-09 peak=450
            HistoryPoint(spring_day_after_jump + INTERVAL_SECONDS, 400.0, 1),  # lower point on same day ignored
            HistoryPoint(spring_day_missing, None, 0),       # missing ignored
            HistoryPoint(fall_day_before_late, 700.0, 1),    # 2025-11-01 peak=700 (#1 highest)
            HistoryPoint(fall_day_ambiguous, 300.0, 1),      # 2025-11-02 peak=300
            HistoryPoint(tie_day_later, 500.0, 1),           # 2025-11-03 peak=500 (tie #2, later date)
        )
        inner = InMemoryContextLoader([InMemorySeriesData(ref, "UTC", points=pts)])
        counter = _CountingContextLoader(inner)
        start_utc = int(datetime(2025, 3, 8, 0, 0, tzinfo=timezone.utc).timestamp())
        end_utc = int(datetime(2025, 11, 5, 0, 0, tzinfo=timezone.utc).timestamp())
        top2 = compute_top_peak_days_pacific(
            counter, ref, start_utc=start_utc, end_utc=end_utc, top_k=2,
            config=StagingConfig(chunk_seconds=60 * 86400),
        )
        self.assertGreater(len(counter.load_context_calls), 1)
        self.assertEqual(top2, frozenset({date(2025, 11, 1), date(2025, 3, 8)}))

        # All-missing returns empty frozenset; negative peaks are preserved cleanly
        missing_loader = InMemoryContextLoader([InMemorySeriesData(ref, "UTC", points=(HistoryPoint(T0, None, 0),))])
        self.assertEqual(compute_top_peak_days_pacific(missing_loader, ref, start_utc=T0, end_utc=T0 + 600, top_k=2), frozenset())
        neg_loader = InMemoryContextLoader([
            InMemorySeriesData(ref, "UTC", points=(HistoryPoint(T0, -10.0, 1), HistoryPoint(T0 + 86400, -5.0, 1)))
        ])
        neg_top1 = compute_top_peak_days_pacific(neg_loader, ref, start_utc=T0, end_utc=T0 + 2 * 86400, top_k=1)
        self.assertEqual(neg_top1, frozenset({datetime.fromtimestamp(T0 + 86400, tz=_PACIFIC_TZ).date()}))

        # Integration check: feeds cleanly into build_folds(..., peak_day_dates_pacific=...)
        subset = HistorySubset(start_utc, end_utc, calendar_filter=CalendarFilter(top_peak_days=2))
        policy = WalkForwardPolicy("expanding", initial_train_seconds=86400, origin_stride_seconds=3600)
        folds = build_folds(subset, policy, horizon_seconds=3600, peak_day_dates_pacific=top2)
        self.assertEqual(len(folds), 1)
        self.assertTrue(
            all(datetime.fromtimestamp(ts, tz=_PACIFIC_TZ).date() in top2 for ts in folds[0].origin_timestamps_utc)
        )


if __name__ == "__main__":
    unittest.main()
