from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_common.testing import FakeClock
from forecast_data.analytics import AnalyticsService
from forecast_data.models import (
    Entity,
    HierarchyEntry,
    Observation,
    Quality,
    to_epoch_utc,
)
from forecast_data.sources.heatpump import HEATPUMP_SPEC
from forecast_data.sources.nz_emi import NZ_EMI_SPEC
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.volatility import compute_level_summaries
from forecast_data.volatility_models import LevelSummaryQuery
from forecast_data.volatility_sql import load_hour_map

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


class VolatilityEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name) / "data")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_hierarchy(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "G1", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "G2", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "E1", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "G1", "island", "NI", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "G2", "island", "SI", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "G1", "network", "NET_A", date(2020, 1, 1), include_in_parent_rollup=True),
                HierarchyEntry("nz_emi", "G2", "network", "NET_B", date(2020, 1, 1), include_in_parent_rollup=True),
            ])
            db.upsert_entities([
                Entity("nz_emi", "G1", "Grid 1", (), T0, T0 + 86400),
                Entity("nz_emi", "G2", "Grid 2", (), T0, T0 + 86400),
                Entity("nz_emi", "E1", "Embedded 1", (), T0, T0 + 86400),
            ])

    def test_exact_lags_gaps_diurnal_and_edge_cases(self) -> None:
        self._seed_hierarchy()
        obs: list[Observation] = []
        slots = 7 * 288
        for i in range(slots):
            ts = T0 + i * 300
            hr = (i // 12) % 24
            g1_val = 100.0 + 50.0 * math.sin(2.0 * math.pi * hr / 24.0)
            if i == 10:
                obs.append(Observation(ts, "nz_emi", "G1", None, True, Quality.RECONCILED))
            elif i != 11:
                obs.append(Observation(ts, "nz_emi", "G1", g1_val, False, Quality.RECONCILED))
            obs.append(Observation(ts, "nz_emi", "G2", 42.0, False, Quality.RECONCILED))
            obs.append(Observation(ts, "nz_emi", "E1", -15.0 if i % 2 == 0 else -5.0, False, Quality.RECONCILED))
        self.store.write_observations(obs)

        q = LevelSummaryQuery("nz_emi", ("entity",), T0, T0 + slots * 300)
        res = compute_level_summaries(self.store, NZ_EMI_SPEC, q, entity_chunk_size=2)[0]
        self.assertEqual((res.level, res.guarded), ("entity", False))
        by_key = {r.key: r for r in res.rows}
        self.assertEqual(set(by_key), {"G1", "G2", "E1"})

        g1 = by_key["G1"]
        self.assertEqual((g1.label, g1.is_embedded, g1.valid_slots), ("Grid 1", False, slots - 2))
        self.assertAlmostEqual(g1.max_gap_min, 10.0)
        self.assertAlmostEqual(g1.diurnal_r2 or 0.0, 1.0, places=4)
        self.assertAlmostEqual(g1.r_24h or 0.0, 1.0, places=4)
        self.assertAlmostEqual(g1.diff_24h_abs_p95_pct or 0.0, 0.0, places=4)
        self.assertGreater(g1.ramp_1h_up_p99_pct or 0.0, 10.0)

        g2 = by_key["G2"]
        self.assertAlmostEqual(g2.flat_5m_pct or 0.0, 100.0)
        self.assertIsNone(g2.r_1h)
        self.assertIsNone(g2.diurnal_r2)

        e1 = by_key["E1"]
        self.assertTrue(e1.is_embedded)
        self.assertAlmostEqual(e1.neg_slot_pct or 0.0, 100.0)
        self.assertIsNone(e1.peak_to_p50)
        self.assertEqual((res.overview.total_keys, res.overview.eligible_keys, res.overview.embedded_keys), (3, 2, 1))

    def test_batched_rollups_exclude_embedded_flag_guard_and_suppress_short_diurnal(self) -> None:
        self._seed_hierarchy()
        obs: list[Observation] = []
        for i in range(1, 24):
            ts = T0 + i * 300
            obs.append(Observation(ts, "nz_emi", "G1", 100.0 + i, False, Quality.RECONCILED))
            obs.append(Observation(ts, "nz_emi", "G2", 50.0, False, Quality.RECONCILED))
            obs.append(Observation(ts, "nz_emi", "E1", 9999.0, False, Quality.RECONCILED))
        self.store.write_observations(obs)

        q = LevelSummaryQuery("nz_emi", ("total", "island", "network"), T0, T0 + 25 * 300)
        results = {r.level: r for r in compute_level_summaries(self.store, NZ_EMI_SPEC, q)}
        self.assertTrue(results["total"].guarded)
        self.assertTrue(results["island"].guarded)
        self.assertFalse(results["network"].guarded)

        nz_row = results["total"].rows[0]
        self.assertEqual((nz_row.key, nz_row.valid_slots, nz_row.expected_slots), ("NZ", 23, 25))
        self.assertAlmostEqual(nz_row.min_kw or 0.0, 151.0)
        self.assertAlmostEqual(nz_row.max_gap_min, 5.0)
        self.assertIsNone(nz_row.diurnal_r2)
        self.assertEqual({r.key for r in results["network"].rows}, {"NET_A", "NET_B"})

    def test_fleet_modes_and_validation(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity("heatpump", "1", "S1", (), T0 - 86400, T0 + 3600),
                Entity("heatpump", "2", "S2", (), T0 + 600, T0 + 3600),
            ])
        self.store.write_observations([
            Observation(T0, "heatpump", "1", 4.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "2", 6.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "heatpump", "1", 8.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "heatpump", "2", 12.0, False, Quality.RECONCILED),
        ])
        q = LevelSummaryQuery("heatpump", ("fleet_total", "per_active_mean", "fixed_cohort"), T0, T0 + 600, cohort_before_utc=T0)
        res = {r.level: r for r in compute_level_summaries(self.store, HEATPUMP_SPEC, q)}
        self.assertAlmostEqual(res["fleet_total"].rows[0].mean_kw or 0.0, 15.0)
        self.assertAlmostEqual(res["per_active_mean"].rows[0].mean_kw or 0.0, 7.5)
        self.assertAlmostEqual(res["fixed_cohort"].rows[0].mean_kw or 0.0, 6.0)
        with self.assertRaises(ValueError):
            compute_level_summaries(self.store, HEATPUMP_SPEC, LevelSummaryQuery("heatpump", ("island",), T0, T0 + 600))
        with self.assertRaises(ValueError):
            compute_level_summaries(self.store, HEATPUMP_SPEC, LevelSummaryQuery("heatpump", ("fixed_cohort",), T0, T0 + 600))

    def test_scoped_fingerprint_and_analytics_cache(self) -> None:
        self._seed_hierarchy()
        self.store.write_observations([
            Observation(T0, "nz_emi", "G1", 100.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "1", 10.0, False, Quality.RECONCILED),
        ])
        fp_hp_before = self.store.fingerprint_window("heatpump", T0, T0 + 600)
        fp_nz_old = self.store.fingerprint_window("nz_emi", T0 - 86400, T0)
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(T0 + 300, "nz_emi", "G1", 150.0, False, Quality.LIVE)])
        self.assertEqual(fp_hp_before, self.store.fingerprint_window("heatpump", T0, T0 + 600))
        self.assertEqual(fp_nz_old, self.store.fingerprint_window("nz_emi", T0 - 86400, T0))

        svc = AnalyticsService(self.store, FakeClock(datetime(2026, 12, 2, tzinfo=timezone.utc)), (NZ_EMI_SPEC, HEATPUMP_SPEC))
        q = LevelSummaryQuery("nz_emi", ("total", "island"), T0, T0 + 600)
        r1 = svc.get_level_summaries(q)
        r2 = svc.get_level_summaries(LevelSummaryQuery("nz_emi", ("island",), T0, T0 + 600))
        self.assertIs(r1[1], r2[0])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(T0 + 300, "nz_emi", "G1", 250.0, False, Quality.LIVE)])
        r3 = svc.get_level_summaries(LevelSummaryQuery("nz_emi", ("island",), T0, T0 + 600))
        self.assertIsNot(r1[1], r3[0])
        self.assertAlmostEqual(r3[0].rows[0].max_kw or 0.0, 250.0)

    def test_load_hour_map_bulk_handles_30d_dst_and_empty_range(self) -> None:
        import duckdb

        dst_start = to_epoch_utc(datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc))
        dst_end = dst_start + 30 * 86400
        with duckdb.connect(":memory:") as con:
            load_hour_map(con, "Pacific/Auckland", dst_start, dst_end)
            rows = con.execute("SELECT hour_epoch, local_hour FROM _hour_map ORDER BY hour_epoch").fetchall()
            self.assertEqual(len(rows), 30 * 24)
            by_epoch = dict(rows)
            self.assertEqual(by_epoch[to_epoch_utc(datetime(2026, 9, 26, 13, 0, tzinfo=timezone.utc))], 1)
            self.assertEqual(by_epoch[to_epoch_utc(datetime(2026, 9, 26, 14, 0, tzinfo=timezone.utc))], 3)
            load_hour_map(con, "UTC", dst_end, dst_end)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM _hour_map").fetchone(), (0,))


if __name__ == "__main__":
    unittest.main()
