"""Boundary tests for `forecast_data.analytics` (hand-written fakes only)."""
from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.analytics import AnalyticsService, SeriesQuery, choose_resolution
from forecast_data.models import (
    Entity, HeatpumpCovariate, Island, NzCovariate, NzHierarchyRow,
    Observation, Quality, ReconciliationType, Source, to_epoch_utc,
)
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeClock

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))  # Tue
T_SAT = to_epoch_utc(datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc))  # Sat


class AnalyticsValidationTest(unittest.TestCase):
    def test_choose_resolution_auto_cutoffs_and_explicit(self) -> None:
        self.assertEqual(choose_resolution(0, 14 * 86400, "auto"), "5m")
        self.assertEqual(choose_resolution(0, 14 * 86400 + 300, "auto"), "1h")
        self.assertEqual(choose_resolution(0, 90 * 86400, "auto"), "1h")
        self.assertEqual(choose_resolution(0, 90 * 86400 + 300, "auto"), "1d")
        self.assertEqual(choose_resolution(0, 86400, "1d"), "1d")
        with self.assertRaises(ValueError):
            choose_resolution(0, 86400, "15m")

    def test_series_query_rejects_invalid_inputs(self) -> None:
        bad_cases = [
            dict(source=Source.NZ_EMI, start_utc=T0 + 1, end_utc=T0 + 600),
            dict(source=Source.NZ_EMI, start_utc=T0 + 300, end_utc=T0),
            dict(source=Source.NZ_EMI, start_utc=T0, end_utc=T0 + 600, level="bad"),
            dict(source=Source.NZ_EMI, start_utc=T0, end_utc=T0 + 600, covariate="outside_temp_c"),
            dict(source=Source.HEATPUMP, start_utc=T0, end_utc=T0 + 600, mode="fixed_cohort"),
            dict(source=Source.HEATPUMP, start_utc=T0, end_utc=T0 + 600, mode="entity"),
            dict(source=Source.HEATPUMP, start_utc=T0, end_utc=T0 + 600, covariate="generation_kw"),
        ]
        for kwargs in bad_cases:
            with self.assertRaises(ValueError):
                SeriesQuery(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            _ = SeriesQuery(Source.NZ_EMI, T0, T0 + 600, level="region").single_series_key


class AnalyticsServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name))
        self.clock = FakeClock(datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))
        self.svc = AnalyticsService(self.store, self.clock)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_nz(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_nz_hierarchy([
                NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 1, 1)),
                NzHierarchyRow("EMB0111", "ENET", Island.NI, "Auckland", ReconciliationType.EN, date(2020, 1, 1), embedded_under_poc="OTA2201"),
                NzHierarchyRow("ISL0661", "ORON", Island.SI, "Canterbury", ReconciliationType.GN, date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity(Source.NZ_EMI, "OTA2201", "Otahuhu", (("island", "NI"),), T0, T0 + 3600),
                Entity(Source.NZ_EMI, "ISL0661", "Islington", (("island", "SI"),), T0, T0 + 3600),
            ])
        self.store.write_observations([
            Observation(T0, Source.NZ_EMI, "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, Source.NZ_EMI, "EMB0111", 50.0, False, Quality.RECONCILED),
            Observation(T0, Source.NZ_EMI, "ISL0661", 40.0, False, Quality.RECONCILED),
            Observation(T0 + 300, Source.NZ_EMI, "OTA2201", 200.0, False, Quality.RECONCILED),
            Observation(T0 + 300, Source.NZ_EMI, "ISL0661", 60.0, False, Quality.RECONCILED),
        ])
        self.store.write_nz_covariates([
            NzCovariate(T0, "OTA2201", generation_kw=10.0, price_nzd_per_mwh=50.0),
            NzCovariate(T0, "ISL0661", generation_kw=5.0, price_nzd_per_mwh=70.0),
            NzCovariate(T0, "EMB0111", generation_kw=99.0, price_nzd_per_mwh=999.0),
        ])

    def test_health_catalog_and_empty_queries(self) -> None:
        empty = self.svc.get_health()
        self.assertEqual(empty.status, "ok")
        self.assertEqual(empty.sources["nz_emi"].observation_count, 0)
        q_empty = SeriesQuery(Source.NZ_EMI, T0, T0 + 3600)
        self.assertEqual(self.svc.get_stats(q_empty).rows[-1].valid_slots, 0)
        self.assertEqual(self.svc.get_profile(q_empty).duration_curve, ())

        self._seed_nz()
        health = self.svc.get_health()
        self.assertEqual(health.sources["nz_emi"].observation_count, 5)
        self.assertEqual(health.sources["nz_emi"].lag_seconds, to_epoch_utc(self.clock.now_utc()) - (T0 + 300))
        cat = self.svc.list_entities(Source.NZ_EMI)
        self.assertEqual((cat.islands, cat.regions, cat.networks), (("NI", "SI"), ("Auckland", "Canterbury"), ("ENET", "ORON", "VECT")))
        self.assertEqual([e.entity_id for e in cat.entities], ["ISL0661", "OTA2201"])
        hp_cat = self.svc.list_entities(Source.HEATPUMP)
        self.assertIn("fixed_cohort", hp_cat.modes)
        self.assertTrue(hp_cat.cohort_presets)

    def test_nz_series_multi_node_overlay_covariate_and_downsampling(self) -> None:
        self._seed_nz()
        res = self.svc.get_series(SeriesQuery(Source.NZ_EMI, T0, T0 + 3600, level="nz_total", resolution="1h", covariate="generation_kw"))
        pt = res.series[0].points[0]
        self.assertEqual((res.resolution, len(res.series)), ("1h", 1))
        self.assertAlmostEqual(pt.load_kw or 0.0, 200.0)
        self.assertAlmostEqual(pt.min_kw or 0.0, 140.0)
        self.assertAlmostEqual(pt.max_kw or 0.0, 260.0)
        self.assertAlmostEqual(pt.covariate or 0.0, 15.0)

        isl = self.svc.get_series(SeriesQuery(Source.NZ_EMI, T0, T0 + 600, level="island", keys=("NI", "SI"), covariate="price_nzd_per_mwh"))
        by_key = {s.key: s for s in isl.series}
        self.assertEqual(sorted(by_key), ["NI", "SI"])
        self.assertAlmostEqual(by_key["NI"].points[0].covariate or 0.0, 50.0)
        self.assertAlmostEqual(by_key["SI"].points[0].load_kw or 0.0, 40.0)

    def test_heatpump_modes_and_covariates(self) -> None:
        early = to_epoch_utc(datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc))
        cutoff = to_epoch_utc(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc))
        late = to_epoch_utc(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity(Source.HEATPUMP, "1", "Old1", (("location", "York"),), early, T0),
                Entity(Source.HEATPUMP, "2", "New2", (("location", "Leeds"),), late, T0),
            ])
        self.store.write_observations([
            Observation(T0, Source.HEATPUMP, "1", 2.0, False, Quality.RECONCILED),
            Observation(T0, Source.HEATPUMP, "2", 4.0, False, Quality.RECONCILED),
        ])
        self.store.write_heatpump_covariates([
            HeatpumpCovariate(T0, "1", immersion_kw=1.0, outside_temp_c=4.0),
            HeatpumpCovariate(T0, "2", immersion_kw=3.0, outside_temp_c=8.0),
        ])
        fleet = self.svc.get_series(SeriesQuery(Source.HEATPUMP, T0, T0 + 300, mode="fleet_total", covariate="immersion_kw"))
        self.assertEqual((fleet.series[0].points[0].load_kw, fleet.series[0].points[0].covariate), (6.0, 4.0))
        mean = self.svc.get_series(SeriesQuery(Source.HEATPUMP, T0, T0 + 300, mode="per_active_mean", covariate="outside_temp_c"))
        self.assertEqual((mean.series[0].points[0].load_kw, mean.series[0].points[0].covariate), (3.0, 6.0))
        cohort = self.svc.get_series(SeriesQuery(Source.HEATPUMP, T0, T0 + 300, mode="fixed_cohort", cohort_before_utc=cutoff))
        self.assertEqual((cohort.series[0].cohort_size, cohort.series[0].points[0].load_kw), (1, 2.0))
        ent = self.svc.get_series(SeriesQuery(Source.HEATPUMP, T0, T0 + 300, mode="entity", keys=("2",)))
        self.assertAlmostEqual(ent.series[0].points[0].load_kw or 0.0, 4.0)

    def test_stats_exact_quantiles_missing_completeness_and_negative_peak_ratio(self) -> None:
        obs = [Observation(T0 + i * 300, Source.HEATPUMP, "1", float(i), False, Quality.RECONCILED) for i in range(101)]
        obs += [Observation(T0 + i * 300, Source.HEATPUMP, "1", None, True, Quality.RECONCILED) for i in range(101, 120)]
        self.store.write_observations(obs)
        end_utc = T0 + 120 * 300
        stats = self.svc.get_stats(SeriesQuery(Source.HEATPUMP, T0, end_utc, mode="entity", keys=("1",)), anchor_utc=end_utc)
        self.assertEqual([r.window for r in stats.rows], ["24h", "7d", "30d", "90d", "1y", "selected"])
        sel = stats.rows[-1]
        self.assertEqual((sel.expected_slots, sel.valid_slots), (120, 101))
        self.assertAlmostEqual(sel.completeness_pct, 101 / 120 * 100.0, places=4)
        self.assertAlmostEqual(sel.p05_kw or 0.0, 5.0)
        self.assertAlmostEqual(sel.p50_kw or 0.0, 50.0)
        self.assertAlmostEqual(sel.std_kw or 0.0, math.sqrt(850.0), places=5)
        self.assertAlmostEqual(sel.p95_kw or 0.0, 95.0)
        self.assertAlmostEqual(sel.p99_kw or 0.0, 99.0)
        self.assertAlmostEqual(sel.p999_kw or 0.0, 99.9, places=3)
        self.assertAlmostEqual(sel.peak_to_p50 or 0.0, 2.0)

        self.store.write_observations([Observation(T0, Source.NZ_EMI, "NEG1", -10.0, False, Quality.RECONCILED)])
        neg_stats = self.svc.get_stats(SeriesQuery(Source.NZ_EMI, T0, T0 + 300, level="gxp", keys=("NEG1",)))
        self.assertIsNone(neg_stats.rows[-1].peak_to_p50)

    def test_profile_diurnal_duration_histogram_and_constant_series(self) -> None:
        self.store.write_observations([
            Observation(T0, Source.HEATPUMP, "1", 10.0, False, Quality.RECONCILED),
            Observation(T0 + 300, Source.HEATPUMP, "1", 20.0, False, Quality.RECONCILED),
            Observation(T0 + 600, Source.HEATPUMP, "1", 30.0, False, Quality.RECONCILED),
            Observation(T_SAT, Source.HEATPUMP, "1", 40.0, False, Quality.RECONCILED),
            Observation(T_SAT + 300, Source.HEATPUMP, "1", 60.0, False, Quality.RECONCILED),
            Observation(T0, Source.NZ_EMI, "FLAT", 25.0, False, Quality.RECONCILED),
        ])
        prof = self.svc.get_profile(SeriesQuery(Source.HEATPUMP, T0, T_SAT + 3600, mode="entity", keys=("1",)), bins=5)
        self.assertEqual((prof.timezone, len(prof.weekday), len(prof.weekend)), ("UTC", 24, 24))
        self.assertEqual((prof.weekday[0].count, prof.weekday[0].p50_kw), (3, 20.0))
        self.assertEqual((prof.weekend[0].count, prof.weekend[0].p50_kw), (2, 50.0))
        self.assertEqual((len(prof.duration_curve), prof.duration_curve[0].load_kw, prof.duration_curve[-1].load_kw), (101, 60.0, 10.0))
        self.assertEqual((len(prof.histogram), sum(b.count for b in prof.histogram)), (5, 5))

        flat = self.svc.get_profile(SeriesQuery(Source.NZ_EMI, T0, T0 + 300, level="gxp", keys=("FLAT",)))
        self.assertEqual((flat.timezone, len(flat.histogram), flat.histogram[0].count), ("Pacific/Auckland", 1, 1))
        with self.assertRaises(ValueError):
            self.svc.get_profile(SeriesQuery(Source.NZ_EMI, T0, T0 + 300, level="gxp", keys=("FLAT",)), bins=0)


if __name__ == "__main__":
    unittest.main()
