from __future__ import annotations

import concurrent.futures
import math
import pathlib
import sqlite3
import tempfile
import threading
import unittest
from collections.abc import Sequence
from datetime import date, datetime, timezone

from forecast_data.analytics import (
    AnalyticsService, LivenessSummary, ResolvedHierarchySpan, SeriesQuery, choose_resolution, resolve_hierarchy_intervals,
)
from forecast_data.hygiene import SourceHygienePolicy, TrailingCoverageGuard
from forecast_data.models import (
    Covariate, CovariateSpec, Entity, HierarchyEntry, HierarchyLevel,
    Observation, Quality, RollupAgg, SourceSpec, to_epoch_utc,
)
from forecast_data.sources.registry import default_source_specs
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore, ScopedDuckDbConnection, SourceFreshnessStats,
)
from forecast_common.testing import FakeClock

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
T_SAT = to_epoch_utc(datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc))

CAISO_SPEC = SourceSpec(
    source_id="caiso_sim",
    display_name="CAISO Sim",
    timezone="America/Los_Angeles",
    earliest_date=date(2026, 1, 1),
    covariates=(CovariateSpec("solar_kw", "Solar (kW)", RollupAgg.SUM),),
    hierarchy_levels=(HierarchyLevel("total", "CAISO Total", default_key="CAISO"), HierarchyLevel("tac", "TAC Area")),
    entity_level_label="Sub-LAP",
    attribution="CAISO Test",
)


class _TrackingStore(DuckDbParquetStore):
    def __init__(self, data_dir: pathlib.Path) -> None:
        super().__init__(data_dir)
        self.freshness_calls = 0
        self.fp_calls = 0
        self.fp_during_scan = 0
        self.include_dim_args: list[bool] = []
        self._in_scan = False

    def fingerprint_observation_store(self) -> tuple[tuple[str, int, int], ...]:
        self.fp_calls += 1
        overlap = self._in_scan
        fp = super().fingerprint_observation_store()
        if overlap or self._in_scan:
            self.fp_during_scan += 1
        return fp

    def inspect_source_freshness(self, sources: Sequence[str] | None = None) -> dict[str, SourceFreshnessStats]:
        self.freshness_calls += 1
        self._in_scan = True
        try:
            return super().inspect_source_freshness(sources)
        finally:
            self._in_scan = False

    def open_query_connection(
        self, *, source: str | None = None, start_utc: int | None = None,
        end_utc: int | None = None, include_covariates: bool = True, include_dimensions: bool = True,
    ) -> ScopedDuckDbConnection:
        self.include_dim_args.append(include_dimensions)
        return super().open_query_connection(
            source=source, start_utc=start_utc, end_utc=end_utc,
            include_covariates=include_covariates, include_dimensions=include_dimensions,
        )


class AnalyticsValidationTest(unittest.TestCase):
    def test_choose_resolution_auto_cutoffs_and_explicit(self) -> None:
        self.assertEqual(choose_resolution(0, 14 * 86400, "auto"), "5m")
        self.assertEqual(choose_resolution(0, 14 * 86400 + 300, "auto"), "1h")
        self.assertEqual(choose_resolution(0, 90 * 86400, "auto"), "1h")
        self.assertEqual(choose_resolution(0, 90 * 86400 + 300, "auto"), "1d")
        self.assertEqual(choose_resolution(0, 86400, "1d"), "1d")
        with self.assertRaises(ValueError):
            choose_resolution(0, 86400, "15m")

    def test_series_query_and_service_reject_invalid_inputs(self) -> None:
        for kwargs in [
            dict(source="BAD", start_utc=T0, end_utc=T0 + 600),
            dict(source="nz_emi", start_utc=T0 + 1, end_utc=T0 + 600),
            dict(source="nz_emi", start_utc=T0 + 300, end_utc=T0),
            dict(source="nz_emi", start_utc=T0, end_utc=T0 + 600, resolution="15m"),
        ]:
            with self.assertRaises(ValueError):
                SeriesQuery(**kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            store = DuckDbParquetStore(pathlib.Path(tmp))
            clk = FakeClock(datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))
            with self.assertRaises(ValueError):
                AnalyticsService(store, clk, ())
            svc = AnalyticsService(store, clk, default_source_specs())
            for q in [
                SeriesQuery("unknown", T0, T0 + 600),
                SeriesQuery("nz_emi", T0, T0 + 600, level="bad"),
                SeriesQuery("nz_emi", T0, T0 + 600, covariate="outside_temp_c"),
                SeriesQuery("heatpump", T0, T0 + 600, level="fixed_cohort"),
                SeriesQuery("heatpump", T0, T0 + 600, level="entity"),
                SeriesQuery("heatpump", T0, T0 + 600, covariate="generation_kw"),
            ]:
                with self.assertRaises(ValueError):
                    svc.get_series(q)
            with self.assertRaises(ValueError):
                svc.get_stats(SeriesQuery("nz_emi", T0, T0 + 600, level="region"))


class AnalyticsServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name))
        self.clock = FakeClock(datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))
        self.svc = AnalyticsService(self.store, self.clock, (*default_source_specs(), CAISO_SPEC))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_nz(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "EMB0111", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "EMB0111", "island", "NI", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "island", "SI", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "region", "Canterbury", date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), T0, T0 + 3600),
                Entity("nz_emi", "ISL0661", "Islington", (("island", "SI"),), T0, T0 + 3600),
            ])
        self.store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "EMB0111", 50.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "ISL0661", 40.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "OTA2201", 200.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "ISL0661", 60.0, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(T0, "nz_emi", "OTA2201", "generation_kw", 10.0),
            Covariate(T0, "nz_emi", "OTA2201", "price_nzd_per_mwh", 50.0),
            Covariate(T0, "nz_emi", "ISL0661", "generation_kw", 5.0),
            Covariate(T0, "nz_emi", "ISL0661", "price_nzd_per_mwh", 70.0),
            Covariate(T0, "nz_emi", "EMB0111", "generation_kw", 99.0),
        ])

    def test_sources_health_catalog_and_empty_queries(self) -> None:
        self.assertEqual([s.source_id for s in self.svc.list_sources()], ["nz_emi", "heatpump", "ercot", "caiso_sim"])
        empty = self.svc.get_health()
        self.assertEqual(set(empty.sources), {"nz_emi", "heatpump", "ercot", "caiso_sim"})
        q_empty = SeriesQuery("nz_emi", T0, T0 + 3600)
        self.assertEqual(self.svc.get_stats(q_empty).rows[-1].valid_slots, 0)
        self.assertEqual(self.svc.get_profile(q_empty).duration_curve, ())

        self._seed_nz()
        self.assertEqual(self.svc.get_health().sources["nz_emi"].observation_count, 5)
        cat = self.svc.list_entities("nz_emi")
        self.assertEqual((cat.groups["island"], cat.groups["region"]), (("NI", "SI"), ("Auckland", "Canterbury")))
        self.assertEqual([c.name for c in cat.covariates], ["generation_kw", "price_nzd_per_mwh"])
        hp_cat = self.svc.list_entities("heatpump")
        self.assertIn("fixed_cohort", [lv.name for lv in hp_cat.levels])
        self.assertTrue(hp_cat.cohort_presets)

    def test_nz_series_multi_node_overlay_and_synthetic_third_source(self) -> None:
        self._seed_nz()
        res = self.svc.get_series(SeriesQuery("nz_emi", T0, T0 + 3600, level="total", resolution="1h", covariate="generation_kw"))
        pt = res.series[0].points[0]
        self.assertEqual((res.resolution, res.covariate_label), ("1h", "Generation (kW)"))
        self.assertAlmostEqual(pt.load_kw or 0.0, 200.0)
        self.assertAlmostEqual(pt.covariate or 0.0, 15.0)

        isl = self.svc.get_series(SeriesQuery("nz_emi", T0, T0 + 600, level="island", keys=("NI", "SI"), covariate="price_nzd_per_mwh"))
        by_key = {s.key: s for s in isl.series}
        self.assertAlmostEqual(by_key["NI"].points[0].covariate or 0.0, 50.0)
        self.assertAlmostEqual(by_key["SI"].points[0].load_kw or 0.0, 40.0)

        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("caiso_sim", [
                HierarchyEntry("caiso_sim", "PGE_1", "total", "CAISO", date(2026, 1, 1)),
                HierarchyEntry("caiso_sim", "PGE_1", "tac", "PGE", date(2026, 1, 1)),
            ])
            db.upsert_entities([Entity("caiso_sim", "PGE_1", "PG&E Bay", first_seen_utc=T0, last_seen_utc=T0)])
        self.store.write_observations([Observation(T0, "caiso_sim", "PGE_1", 500.0, False, Quality.RECONCILED)])
        self.store.write_covariates([Covariate(T0, "caiso_sim", "PGE_1", "solar_kw", 120.0)])
        c_ser = self.svc.get_series(SeriesQuery("caiso_sim", T0, T0 + 300, covariate="solar_kw"))
        self.assertEqual((c_ser.series[0].key, c_ser.series[0].points[0].load_kw, c_ser.series[0].points[0].covariate), ("CAISO", 500.0, 120.0))
        self.assertEqual(self.svc.get_profile(SeriesQuery("caiso_sim", T0, T0 + 300)).timezone, "America/Los_Angeles")

    def test_heatpump_modes_per_active_mean_averages_sum_covariates(self) -> None:
        early = to_epoch_utc(datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc))
        cutoff = to_epoch_utc(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc))
        late = to_epoch_utc(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity("heatpump", "1", "Old1", (("location", "York"),), early, T0),
                Entity("heatpump", "2", "New2", (("location", "Leeds"),), late, T0),
            ])
        self.store.write_observations([
            Observation(T0, "heatpump", "1", 2.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "2", 4.0, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(T0, "heatpump", "1", "immersion_kw", 1.0),
            Covariate(T0, "heatpump", "2", "immersion_kw", 3.0),
            Covariate(T0, "heatpump", "1", "outside_temp_c", 4.0),
            Covariate(T0, "heatpump", "2", "outside_temp_c", 8.0),
        ])
        fleet = self.svc.get_series(SeriesQuery("heatpump", T0, T0 + 300, level="fleet_total", covariate="immersion_kw"))
        self.assertEqual((fleet.series[0].points[0].load_kw, fleet.series[0].points[0].covariate), (6.0, 4.0))
        mean = self.svc.get_series(SeriesQuery("heatpump", T0, T0 + 300, level="per_active_mean", covariate="immersion_kw"))
        self.assertEqual((mean.series[0].points[0].load_kw, mean.series[0].points[0].covariate), (3.0, 2.0))
        cohort = self.svc.get_series(SeriesQuery("heatpump", T0, T0 + 300, level="fixed_cohort", cohort_before_utc=cutoff))
        self.assertEqual((cohort.series[0].cohort_size, cohort.series[0].points[0].load_kw), (1, 2.0))
        ent = self.svc.get_series(SeriesQuery("heatpump", T0, T0 + 300, level="entity", keys=("2",)))
        self.assertAlmostEqual(ent.series[0].points[0].load_kw or 0.0, 4.0)

    def test_stats_quantiles_completeness_and_profile(self) -> None:
        obs = [Observation(T0 + i * 300, "heatpump", "1", float(i), False, Quality.RECONCILED) for i in range(101)]
        obs += [Observation(T0 + i * 300, "heatpump", "1", None, True, Quality.RECONCILED) for i in range(101, 120)]
        obs += [
            Observation(T_SAT, "heatpump", "1", 40.0, False, Quality.RECONCILED),
            Observation(T_SAT + 300, "heatpump", "1", 60.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "NEG1", -10.0, False, Quality.RECONCILED),
        ]
        self.store.write_observations(obs)
        end_utc = T0 + 120 * 300
        stats = self.svc.get_stats(SeriesQuery("heatpump", T0, end_utc, level="entity", keys=("1",)), anchor_utc=end_utc)
        sel = stats.rows[-1]
        self.assertEqual((sel.expected_slots, sel.valid_slots), (120, 101))
        self.assertAlmostEqual(sel.p50_kw or 0.0, 50.0)
        self.assertAlmostEqual(sel.std_kw or 0.0, math.sqrt(850.0), places=5)
        self.assertAlmostEqual(sel.peak_to_p50 or 0.0, 2.0)
        self.assertIsNone(self.svc.get_stats(SeriesQuery("nz_emi", T0, T0 + 300, level="entity", keys=("NEG1",))).rows[-1].peak_to_p50)

        prof = self.svc.get_profile(SeriesQuery("heatpump", T0, T_SAT + 3600, level="entity", keys=("1",)), bins=5)
        self.assertEqual((prof.timezone, len(prof.weekday), len(prof.weekend), len(prof.duration_curve), len(prof.histogram)), ("UTC", 24, 24, 101, 5))
        self.assertEqual((prof.weekend[0].count, prof.weekend[0].p50_kw), (2, 50.0))
        with self.assertRaises(ValueError):
            self.svc.get_profile(SeriesQuery("nz_emi", T0, T0 + 300, level="entity", keys=("NEG1",)), bins=0)
        with self.assertRaises(ValueError):
            AnalyticsService(self.store, self.clock, default_source_specs(), max_concurrent_queries=0)
        with self.assertRaises(ValueError):
            AnalyticsService(self.store, self.clock, default_source_specs(), max_concurrent_queries=True)

    def test_health_cache_invalidation_bounds_stats_windows_and_concurrency_cap(self) -> None:
        self._seed_nz()
        bounded = AnalyticsService(self.store, self.clock, default_source_specs(), max_concurrent_queries=2)
        self.assertEqual(bounded.max_concurrent_queries, 2)
        h1 = bounded.get_health()
        self.assertEqual(h1.sources["nz_emi"].observation_count, 5)
        self.assertEqual(bounded.get_source_bounds("nz_emi")[:2], (T0, T0 + 300))

        self.clock.advance(600)
        h2 = bounded.get_health()
        self.assertEqual(h2.sources["nz_emi"].lag_seconds, (h1.sources["nz_emi"].lag_seconds or 0) + 600)
        self.store.write_observations([Observation(T0 + 600, "nz_emi", "OTA2201", 300.0, False, Quality.RECONCILED)])
        h3 = bounded.get_health()
        self.assertEqual((h3.sources["nz_emi"].observation_count, h3.sources["nz_emi"].latest_utc), (6, T0 + 600))

        q = SeriesQuery("nz_emi", T0, T0 + 900, level="total")
        self.assertEqual([r.window for r in bounded.get_stats(q).rows], ["24h", "7d", "selected"])
        self.assertEqual([r.window for r in bounded.get_stats(q, windows="all").rows], ["24h", "7d", "30d", "90d", "1y", "selected"])
        self.assertEqual([r.window for r in bounded.get_stats(q, windows="30d").rows], ["30d", "selected"])
        with self.assertRaises(ValueError):
            bounded.get_stats(q, windows="bogus")

    def test_resolve_hierarchy_intervals_dst_precedence_and_key_filtering(self) -> None:
        spr_start = to_epoch_utc(datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc))
        spr_mid = to_epoch_utc(datetime(2026, 9, 27, 11, 0, tzinfo=timezone.utc))
        spr_end = to_epoch_utc(datetime(2026, 9, 28, 11, 0, tzinfo=timezone.utc))
        entries = (
            HierarchyEntry("nz_emi", "OTA", "region", "Auckland", date(2020, 1, 1)),
            HierarchyEntry("nz_emi", "OTA", "region", "MetroB", date(2026, 9, 28)),
            HierarchyEntry("nz_emi", "OTA", "region", "MetroA", date(2026, 9, 28)),
            HierarchyEntry("nz_emi", "EMB", "region", "Auckland", date(2020, 1, 1), include_in_parent_rollup=False),
        )
        spans = resolve_hierarchy_intervals(entries, tz="Pacific/Auckland", start_utc=spr_start, end_utc=spr_end)
        self.assertEqual(spans, (
            ResolvedHierarchySpan("OTA", "Auckland", spr_start, spr_mid),
            ResolvedHierarchySpan("OTA", "MetroA", spr_mid, spr_end),
        ))
        filtered = resolve_hierarchy_intervals(
            entries, tz="Pacific/Auckland", start_utc=spr_start, end_utc=spr_end, keys=("Auckland",),
        )
        self.assertEqual(filtered, (ResolvedHierarchySpan("OTA", "Auckland", spr_start, spr_mid),))

        fb_start = to_epoch_utc(datetime(2026, 4, 4, 11, 0, tzinfo=timezone.utc))
        fb_end = to_epoch_utc(datetime(2026, 4, 5, 12, 0, tzinfo=timezone.utc))
        fb_entries = (HierarchyEntry("nz_emi", "OTA", "region", "Auckland", date(2026, 4, 5), date(2026, 4, 5)),)
        fb_spans = resolve_hierarchy_intervals(fb_entries, tz="Pacific/Auckland", start_utc=fb_start - 3600, end_utc=fb_end + 3600)
        self.assertEqual(fb_spans, (ResolvedHierarchySpan("OTA", "Auckland", fb_start, fb_end),))
        self.assertEqual(fb_end - fb_start, 25 * 3600)

    def test_hierarchy_query_mid_window_reassignment_uses_no_window_operator(self) -> None:
        t_day1 = to_epoch_utc(datetime(2026, 12, 1, 10, 55, tzinfo=timezone.utc))
        t_day2 = to_epoch_utc(datetime(2026, 12, 1, 11, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "network", "Auckland", date(2020, 1, 1), date(2026, 12, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "network", "AucklandMetro", date(2026, 12, 2)),
            ])
        self.store.write_observations([
            Observation(t_day1, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(t_day2, "nz_emi", "OTA2201", 200.0, False, Quality.RECONCILED),
        ])
        res = self.svc.get_series(SeriesQuery("nz_emi", t_day1, t_day2 + 300, level="network", keys=("Auckland", "AucklandMetro")))
        by_key = {s.key: [(p.timestamp_utc, p.load_kw) for p in s.points] for s in res.series}
        self.assertEqual(by_key, {"Auckland": [(t_day1, 100.0)], "AucklandMetro": [(t_day2, 200.0)]})

        plan = self.svc.explain_series(SeriesQuery("nz_emi", t_day1, t_day2 + 300, level="network", keys=("Auckland",)))
        self.assertTrue(plan)
        self.assertNotIn("WINDOW", plan)

    def test_concurrent_cold_health_is_single_flight_and_dimensions_scoped(self) -> None:
        self._seed_nz()
        tracked = _TrackingStore(self.store.data_dir)
        svc = AnalyticsService(tracked, self.clock, default_source_specs(), max_concurrent_queries=2)
        barrier = threading.Barrier(4)

        def _call_health(_: int) -> int:
            barrier.wait()
            return svc.get_health().sources["nz_emi"].observation_count

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(_call_health, range(4)))
        self.assertEqual(counts, [5, 5, 5, 5])
        self.assertEqual((tracked.freshness_calls, tracked.fp_during_scan), (1, 0))

        con = sqlite3.connect(self.store.state_db_path, timeout=30.0)
        try:
            con.execute("SELECT COUNT(*) FROM entities").fetchall()
            self.assertEqual(svc.get_health().sources["nz_emi"].observation_count, 5)
        finally:
            con.close()
        self.assertEqual(tracked.freshness_calls, 1)

        tracked.include_dim_args.clear()
        svc.get_series(SeriesQuery("nz_emi", T0, T0 + 600, level="total"))
        svc.get_stats(SeriesQuery("nz_emi", T0, T0 + 600, level="total"))
        svc.get_profile(SeriesQuery("nz_emi", T0, T0 + 600, level="total"))
        svc.get_series(SeriesQuery("heatpump", T0, T0 + 600, level="fixed_cohort", cohort_before_utc=T0))
        self.assertEqual(tracked.include_dim_args, [False, False, False, True])

    def test_get_liveness_returns_clock_without_scanning_store(self) -> None:
        self._seed_nz()
        tracked = _TrackingStore(self.store.data_dir)
        svc = AnalyticsService(tracked, self.clock, default_source_specs())
        live1 = svc.get_liveness()
        self.assertEqual(live1, LivenessSummary(status="ok", now_utc=to_epoch_utc(self.clock.now_utc())))
        self.clock.advance(45)
        live2 = svc.get_liveness()
        self.assertEqual(live2, LivenessSummary(status="ok", now_utc=live1.now_utc + 45))
        self.assertEqual((tracked.freshness_calls, tracked.fp_calls), (0, 0))

    def test_fleet_total_causal_coverage_guard_and_custom_hierarchy_guard(self) -> None:
        t_prev_month = to_epoch_utc(datetime(2026, 11, 30, 23, 50, tzinfo=timezone.utc))
        t_cliff = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        t_recov = t_cliff + 300
        obs = [
            Observation(t_prev_month + step, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED)
            for step in (0, 300)
            for i in range(20)
        ]
        obs += [Observation(t_cliff, "heatpump", f"S{i}", 2.0, False, Quality.RECONCILED) for i in range(3)]
        obs += [Observation(t_recov, "heatpump", f"S{i}", 1.5, False, Quality.RECONCILED) for i in range(20)]
        self.store.write_observations(obs)
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("heatpump", f"S{i}", f"Site {i}", (), t_prev_month - 86400, t_recov) for i in range(20)])

        fleet = self.svc.get_series(SeriesQuery("heatpump", t_cliff, t_recov + 300, level="fleet_total", resolution="5m"))
        pts = fleet.series[0].points
        self.assertEqual([(p.timestamp_utc, p.load_kw, p.active_entities) for p in pts], [
            (t_cliff, None, 3.0),
            (t_recov, 30.0, 20.0),
        ])
        mean_pts = self.svc.get_series(SeriesQuery("heatpump", t_cliff, t_recov + 300, level="per_active_mean", resolution="5m")).series[0].points
        self.assertEqual(mean_pts[0].load_kw, 2.0)
        coh_pts = self.svc.get_series(
            SeriesQuery("heatpump", t_cliff, t_recov + 300, level="fixed_cohort", cohort_before_utc=t_prev_month, resolution="5m")
        ).series[0].points
        self.assertEqual([(p.load_kw, p.active_entities) for p in coh_pts], [(None, 3.0), (30.0, 20.0)])
        comp = self.svc.get_daily_completeness("heatpump", t_cliff, t_cliff + 86400)
        self.assertEqual(comp[0].valid_slots, 1)

        guarded_spec = SourceSpec(
            source_id="grid_g", display_name="Grid G", timezone="UTC", earliest_date=date(2026, 1, 1),
            hierarchy_levels=(HierarchyLevel("zone", "Zone"),),
            hygiene=SourceHygienePolicy(series_guards=(TrailingCoverageGuard(levels=("zone",), window_seconds=3600, min_coverage_ratio=0.8, min_reference_entities=10),)),
        )
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("grid_g", [HierarchyEntry("grid_g", f"G{i}", "zone", "Z1", date(2026, 1, 1)) for i in range(12)])
        g_obs = [Observation(T0, "grid_g", f"G{i}", 10.0, False, Quality.RECONCILED) for i in range(12)]
        g_obs += [Observation(T0 + 300, "grid_g", f"G{i}", 10.0, False, Quality.RECONCILED) for i in range(2)]
        self.store.write_observations(g_obs)
        g_svc = AnalyticsService(self.store, self.clock, (guarded_spec,))
        g_pts = g_svc.get_series(SeriesQuery("grid_g", T0, T0 + 600, level="zone", keys=("Z1",), resolution="5m")).series[0].points
        self.assertEqual([(p.load_kw, p.active_entities) for p in g_pts], [(120.0, 12.0), (None, 2.0)])

    def test_nz_emi_causal_coverage_guard_on_total_and_island(self) -> None:
        t_ref = T0
        t_drop = T0 + 300
        t_ok = T0 + 600
        hier = [
            HierarchyEntry("nz_emi", f"P{i:03d}", lvl, grp, date(2026, 1, 1))
            for i in range(55)
            for lvl, grp in (("total", "NZ"), ("island", "NI"), ("region", "Auckland"), ("network", "VECT"))
        ]
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", hier)
        obs = [Observation(t_ref, "nz_emi", f"P{i:03d}", 100.0, False, Quality.RECONCILED) for i in range(55)]
        obs += [Observation(t_drop, "nz_emi", f"P{i:03d}", 100.0, False, Quality.RECONCILED) for i in range(10)]
        obs += [Observation(t_ok, "nz_emi", f"P{i:03d}", 100.0, False, Quality.RECONCILED) for i in range(50)]
        self.store.write_observations(obs)

        tot = self.svc.get_series(SeriesQuery("nz_emi", t_drop, t_ok + 300, level="total", resolution="5m")).series[0].points
        isl = self.svc.get_series(SeriesQuery("nz_emi", t_drop, t_ok + 300, level="island", keys=("NI",), resolution="5m")).series[0].points
        reg = self.svc.get_series(SeriesQuery("nz_emi", t_drop, t_ok + 300, level="region", keys=("Auckland",), resolution="5m")).series[0].points
        net = self.svc.get_series(SeriesQuery("nz_emi", t_drop, t_ok + 300, level="network", keys=("VECT",), resolution="5m")).series[0].points
        self.assertEqual([(p.load_kw, p.active_entities) for p in tot], [(None, 10.0), (5000.0, 50.0)])
        self.assertEqual([(p.load_kw, p.active_entities) for p in isl], [(None, 10.0), (5000.0, 50.0)])
        self.assertEqual([(p.load_kw, p.active_entities) for p in reg], [(None, 10.0), (5000.0, 50.0)])
        self.assertEqual([(p.load_kw, p.active_entities) for p in net], [(1000.0, 10.0), (5000.0, 50.0)])

    def test_readiness_caches_healthy_db_and_invalidates_on_change(self) -> None:
        with StateDb(self.store.state_db_path):
            pass
        first = self.svc.get_readiness()
        self.assertEqual(first.status, "ok")
        self.assertEqual(first.databases["state"].detail, "ok")
        self.assertEqual(first.databases["forecasting"].detail, "absent")
        self.assertIn("state", self.svc._readiness_cache)

        second = self.svc.get_readiness()
        self.assertEqual(second.status, "ok")

        self.store.state_db_path.write_bytes(b"corrupt-state-db")
        corrupt = self.svc.get_readiness()
        self.assertEqual(corrupt.status, "error")
        self.assertFalse(corrupt.databases["state"].ok)
        self.assertNotIn("state", self.svc._readiness_cache)


if __name__ == "__main__":
    unittest.main()
