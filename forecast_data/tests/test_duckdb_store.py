"""Boundary tests for `forecast_data.storage.duckdb_store`."""
from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.models import (
    Entity, HeatpumpCovariate, Island, NzCovariate, NzHierarchyRow,
    Observation, Quality, ReconciliationType, Source, to_epoch_utc,
)
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore

# 2026-11-30T11:00:00Z == 2026-12-01T00:00:00+13:00 (NZDT) -> NZ date 2026-12-01, UTC month 2026-11
TS_NOV = to_epoch_utc(datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc))
# 2026-12-02T00:00:00Z -> NZ date 2026-12-02, UTC month 2026-12
TS_DEC = to_epoch_utc(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc))
TS_DEC2 = TS_DEC + 300


class DuckDbParquetStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.store = DuckDbParquetStore(self.data_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_store_opens_clean_views(self) -> None:
        with self.store.open_query_connection() as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM v_observations").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM v_covariates").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM v_entities").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM v_nz_hierarchy").fetchone()[0], 0)

    def test_atomic_parquet_write_idempotent_and_reconciled_wins(self) -> None:
        live = Observation(TS_DEC, Source.NZ_EMI, "OTA2201", 100.0, False, Quality.LIVE)
        rec = Observation(TS_DEC, Source.NZ_EMI, "OTA2201", 102.0, False, Quality.RECONCILED)
        missing = Observation(TS_DEC2, Source.NZ_EMI, "OTA2201", None, True, Quality.RECONCILED)

        self.store.write_observations([live])
        self.store.write_observations([rec, missing])
        self.store.write_observations([live])  # must not downgrade reconciled

        part = self.store.partition_path("observations", Source.NZ_EMI, 2026, 12)
        self.assertTrue(part.is_file())
        self.assertEqual(list(part.parent.glob("*.tmp")), [])

        with self.store.open_query_connection() as con:
            rows = con.execute(
                "SELECT timestamp_utc, load_kw, is_missing, quality FROM v_observations ORDER BY timestamp_utc"
            ).fetchall()
        self.assertEqual(rows, [(TS_DEC, 102.0, False, "reconciled"), (TS_DEC2, None, True, "reconciled")])

    def test_compact_from_sqlite_and_unified_view_precedence(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_NOV, Source.NZ_EMI, "OTA2201", 90.0, False, Quality.RECONCILED),
                Observation(TS_DEC, Source.NZ_EMI, "OTA2201", 110.0, False, Quality.LIVE),
                Observation(TS_DEC2, Source.HEATPUMP, "42", 1.25, False, Quality.LIVE),
            ])
            db.upsert_nz_covariates([NzCovariate(TS_NOV, "OTA2201", generation_kw=20.0, price_nzd_per_mwh=55.0)])
            db.upsert_heatpump_covariates([
                HeatpumpCovariate(TS_DEC2, "42", immersion_kw=0.5, outside_temp_c=6.0, quality=Quality.LIVE)
            ])

        # Compact only rows older than TS_DEC: TS_NOV moves to Parquet, TS_DEC/TS_DEC2 remain in SQLite.
        summary = self.store.compact_from_sqlite(cutoff_utc=TS_DEC, prune_sqlite=True)
        self.assertEqual((summary.observations_compacted, summary.covariates_compacted), (1, 1))
        self.assertEqual(self.store.compact_from_sqlite(cutoff_utc=TS_DEC).observations_compacted, 0)

        # Put a stale live row for TS_NOV back in SQLite; Parquet reconciled must still win in v_observations!
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(TS_NOV, Source.NZ_EMI, "OTA2201", 80.0, False, Quality.LIVE)])

        with self.store.open_query_connection() as con:
            obs = con.execute(
                "SELECT timestamp_utc, source, entity_id, load_kw, quality FROM v_observations ORDER BY timestamp_utc, source"
            ).fetchall()
            cov = con.execute(
                "SELECT source, generation_kw, outside_temp_c FROM v_covariates ORDER BY source"
            ).fetchall()
        self.assertEqual(obs, [
            (TS_NOV, "nz_emi", "OTA2201", 90.0, "reconciled"),
            (TS_DEC, "nz_emi", "OTA2201", 110.0, "live"),
            (TS_DEC2, "heatpump", "42", 1.25, "live"),
        ])
        self.assertEqual(cov, [("heatpump", None, 6.0), ("nz_emi", 20.0, None)])

    def test_nz_four_level_rollup_excludes_embedded_and_uses_effective_dates(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_nz_hierarchy([
                NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 1, 1), date(2026, 12, 1)),
                NzHierarchyRow("OTA2201", "VECT", Island.NI, "AucklandMetro", ReconciliationType.GN, date(2026, 12, 2)),
                NzHierarchyRow("EMB0111", "ENET", Island.NI, "Auckland", ReconciliationType.EN, date(2020, 1, 1), embedded_under_poc="OTA2201"),
                NzHierarchyRow("ISL0661", "ORON", Island.SI, "Canterbury", ReconciliationType.GN, date(2020, 1, 1)),
            ])
        self.store.write_observations([
            # TS_NOV is NZ date 2026-12-01 -> OTA2201 in "Auckland", EMB0111 excluded from parent sums
            Observation(TS_NOV, Source.NZ_EMI, "OTA2201", 1000.0, False, Quality.RECONCILED),
            Observation(TS_NOV, Source.NZ_EMI, "EMB0111", 250.0, False, Quality.RECONCILED),
            Observation(TS_NOV, Source.NZ_EMI, "ISL0661", 400.0, False, Quality.RECONCILED),
            # TS_DEC is NZ date 2026-12-02 -> OTA2201 switched region to "AucklandMetro"
            Observation(TS_DEC, Source.NZ_EMI, "OTA2201", 1200.0, False, Quality.RECONCILED),
        ])

        nz_tot = self.store.query_nz_rollup("nz_total", TS_NOV, TS_DEC + 300)
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in nz_tot], [
            (TS_NOV, "NZ", 1400.0),
            (TS_DEC, "NZ", 1200.0),
        ])
        ni = self.store.query_nz_rollup("island", TS_NOV, TS_DEC + 300, group_key="NI")
        self.assertEqual([(r.timestamp_utc, r.load_kw) for r in ni], [(TS_NOV, 1000.0), (TS_DEC, 1200.0)])
        regions = self.store.query_nz_rollup("region", TS_NOV, TS_DEC + 300)
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in regions], [
            (TS_NOV, "Auckland", 1000.0),
            (TS_NOV, "Canterbury", 400.0),
            (TS_DEC, "AucklandMetro", 1200.0),
        ])
        # Direct GXP drilldown still exposes embedded POC.
        emb = self.store.query_nz_rollup("gxp", TS_NOV, TS_DEC, group_key="EMB0111")
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in emb], [(TS_NOV, "EMB0111", 250.0)])

    def test_heatpump_fleet_mean_and_fixed_cohort_aggregates(self) -> None:
        early = to_epoch_utc(datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc))
        cutoff = to_epoch_utc(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc))
        late = to_epoch_utc(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity(Source.HEATPUMP, "1", "Old1", first_seen_utc=early, last_seen_utc=TS_DEC2),
                Entity(Source.HEATPUMP, "2", "Old2", first_seen_utc=early, last_seen_utc=TS_DEC2),
                Entity(Source.HEATPUMP, "3", "New3", first_seen_utc=late, last_seen_utc=TS_DEC2),
            ])
        self.store.write_observations([
            Observation(TS_DEC, Source.HEATPUMP, "1", 2.0, False, Quality.RECONCILED),
            Observation(TS_DEC, Source.HEATPUMP, "2", None, True, Quality.RECONCILED),
            Observation(TS_DEC, Source.HEATPUMP, "3", 4.0, False, Quality.RECONCILED),
        ])

        fleet = self.store.query_heatpump_aggregate("fleet_total", TS_DEC, TS_DEC2)
        self.assertEqual([(r.load_kw, r.active_entities) for r in fleet], [(6.0, 2)])
        mean = self.store.query_heatpump_aggregate("per_active_mean", TS_DEC, TS_DEC2)
        self.assertEqual([(r.load_kw, r.active_entities) for r in mean], [(3.0, 2)])
        cohort = self.store.query_heatpump_aggregate("fixed_cohort", TS_DEC, TS_DEC2, cohort_before_utc=cutoff)
        self.assertEqual([(r.load_kw, r.active_entities, r.cohort_size) for r in cohort], [(2.0, 1, 2)])

    def test_invalid_rollup_and_aggregate_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.store.query_nz_rollup("bogus", TS_DEC, TS_DEC2)
        with self.assertRaises(ValueError):
            self.store.query_heatpump_aggregate("bogus", TS_DEC, TS_DEC2)
        with self.assertRaises(ValueError):
            self.store.query_heatpump_aggregate("fixed_cohort", TS_DEC, TS_DEC2)


if __name__ == "__main__":
    unittest.main()
