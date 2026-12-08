"""Boundary tests for `forecast_data.storage.duckdb_store` (v2 schema)."""
from __future__ import annotations

import concurrent.futures
import pathlib
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timezone

import duckdb

from forecast_data.models import (
    Covariate,
    Entity,
    HierarchyEntry,
    Observation,
    Quality,
    SchemaVersionError,
    to_epoch_utc,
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
            self.assertEqual(con.execute("SELECT COUNT(*) FROM v_entity_hierarchy").fetchone()[0], 0)

    def test_atomic_parquet_write_idempotent_and_reconciled_wins(self) -> None:
        live = Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.LIVE)
        rec = Observation(TS_DEC, "nz_emi", "OTA2201", 102.0, False, Quality.RECONCILED)
        missing = Observation(TS_DEC2, "nz_emi", "OTA2201", None, True, Quality.RECONCILED)

        self.store.write_observations([live])
        self.store.write_observations([rec, missing])
        self.store.write_observations([live])

        part = self.store.partition_path("observations", "nz_emi", 2026, 12)
        self.assertTrue(part.is_file())
        self.assertEqual(list(part.parent.glob("*.tmp")), [])

        cov_live = Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 10.0, Quality.LIVE)
        cov_rec = Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 12.0, Quality.RECONCILED)
        cov_p = Covariate(TS_DEC, "nz_emi", "OTA2201", "price_nzd_per_mwh", 55.0, Quality.RECONCILED)
        self.store.write_covariates([cov_live, cov_p])
        self.store.write_covariates([cov_rec])
        self.store.write_covariates([cov_live])

        with self.store.open_query_connection() as con:
            obs = con.execute(
                "SELECT timestamp_utc, load_kw, is_missing, quality FROM v_observations ORDER BY timestamp_utc"
            ).fetchall()
            cov = con.execute(
                "SELECT name, value, quality FROM v_covariates ORDER BY name"
            ).fetchall()
        self.assertEqual(obs, [(TS_DEC, 102.0, False, "reconciled"), (TS_DEC2, None, True, "reconciled")])
        self.assertEqual(cov, [("generation_kw", 12.0, "reconciled"), ("price_nzd_per_mwh", 55.0, "reconciled")])

    def test_compact_from_sqlite_and_unified_view_precedence(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
                Observation(TS_DEC, "nz_emi", "OTA2201", 110.0, False, Quality.LIVE),
                Observation(TS_DEC2, "caiso", "PGE_1", 400.0, False, Quality.LIVE),
            ])
            db.upsert_covariates([
                Covariate(TS_NOV, "nz_emi", "OTA2201", "generation_kw", 20.0, Quality.RECONCILED),
                Covariate(TS_DEC2, "caiso", "PGE_1", "solar_kw", 120.0, Quality.LIVE),
            ])

        summary = self.store.compact_from_sqlite(cutoff_utc=TS_DEC, prune_sqlite=True)
        self.assertEqual((summary.observations_compacted, summary.covariates_compacted), (1, 1))
        self.assertEqual(self.store.compact_from_sqlite(cutoff_utc=TS_DEC).observations_compacted, 0)

        # Put stale live rows for TS_NOV back in SQLite; Parquet reconciled must still win.
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(TS_NOV, "nz_emi", "OTA2201", 80.0, False, Quality.LIVE)])
            db.upsert_covariates([Covariate(TS_NOV, "nz_emi", "OTA2201", "generation_kw", 1.0, Quality.LIVE)])

        with self.store.open_query_connection() as con:
            obs = con.execute(
                "SELECT timestamp_utc, source, entity_id, load_kw, quality FROM v_observations ORDER BY timestamp_utc, source"
            ).fetchall()
            cov = con.execute(
                "SELECT source, name, value, quality FROM v_covariates ORDER BY source, name"
            ).fetchall()
        self.assertEqual(obs, [
            (TS_NOV, "nz_emi", "OTA2201", 90.0, "reconciled"),
            (TS_DEC, "nz_emi", "OTA2201", 110.0, "live"),
            (TS_DEC2, "caiso", "PGE_1", 400.0, "live"),
        ])
        self.assertEqual(cov, [("caiso", "solar_kw", 120.0, "live"), ("nz_emi", "generation_kw", 20.0, "reconciled")])

    def test_rejects_v1_sqlite_and_v1_wide_covariate_parquet(self) -> None:
        v1_dir = self.data_dir / "v1_db"
        v1_dir.mkdir()
        with sqlite3.connect(v1_dir / "state.sqlite") as con:
            con.execute("CREATE TABLE live_observations (timestamp_utc INTEGER)")
        v1_store = DuckDbParquetStore(v1_dir)
        with self.assertRaises(SchemaVersionError):
            v1_store.open_query_connection()
        with self.assertRaises(SchemaVersionError):
            v1_store.compact_from_sqlite()

        v1_pq_dir = self.data_dir / "v1_pq"
        bad_part = v1_pq_dir / "parquet" / "covariates" / "source=nz_emi" / "year=2026" / "month=12" / "part.parquet"
        bad_part.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(":memory:") as con:
            con.execute(
                f"COPY (SELECT {TS_DEC}::BIGINT AS timestamp_utc, 'OTA'::VARCHAR AS entity_id, "
                "10.0::DOUBLE AS generation_kw, 'reconciled'::VARCHAR AS quality) "
                f"TO '{bad_part}' (FORMAT PARQUET)"
            )
        pq_store = DuckDbParquetStore(v1_pq_dir)
        with self.assertRaises(SchemaVersionError):
            pq_store.open_query_connection()
        with self.assertRaises(SchemaVersionError):
            pq_store.write_covariates([Covariate(TS_DEC, "nz_emi", "OTA", "generation_kw", 10.0)])

    def test_generic_hierarchy_rollup_excludes_embedded_and_uses_effective_dates(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 1, 1), date(2026, 12, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "region", "AucklandMetro", date(2026, 12, 2)),
                HierarchyEntry("nz_emi", "EMB0111", "total", "NZ", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "EMB0111", "region", "Auckland", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "region", "Canterbury", date(2020, 1, 1)),
            ])
        self.store.write_observations([
            Observation(TS_NOV, "nz_emi", "OTA2201", 1000.0, False, Quality.RECONCILED),
            Observation(TS_NOV, "nz_emi", "EMB0111", 250.0, False, Quality.RECONCILED),
            Observation(TS_NOV, "nz_emi", "ISL0661", 400.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA2201", 1200.0, False, Quality.RECONCILED),
        ])

        nz_tot = self.store.query_hierarchy_rollup("nz_emi", "total", TS_NOV, TS_DEC + 300, timezone="Pacific/Auckland")
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in nz_tot], [
            (TS_NOV, "NZ", 1400.0), (TS_DEC, "NZ", 1200.0),
        ])
        regions = self.store.query_hierarchy_rollup("nz_emi", "region", TS_NOV, TS_DEC + 300, timezone="Pacific/Auckland")
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in regions], [
            (TS_NOV, "Auckland", 1000.0), (TS_NOV, "Canterbury", 400.0), (TS_DEC, "AucklandMetro", 1200.0),
        ])
        emb = self.store.query_hierarchy_rollup("nz_emi", "entity", TS_NOV, TS_DEC, group_key="EMB0111")
        self.assertEqual([(r.timestamp_utc, r.group_key, r.load_kw) for r in emb], [(TS_NOV, "EMB0111", 250.0)])

    def test_generic_fleet_aggregates_and_invalid_arguments(self) -> None:
        early = to_epoch_utc(datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc))
        cutoff = to_epoch_utc(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc))
        late = to_epoch_utc(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity("heatpump", "1", "Old1", first_seen_utc=early, last_seen_utc=TS_DEC2),
                Entity("heatpump", "2", "Old2", first_seen_utc=early, last_seen_utc=TS_DEC2),
                Entity("heatpump", "3", "New3", first_seen_utc=late, last_seen_utc=TS_DEC2),
            ])
        self.store.write_observations([
            Observation(TS_DEC, "heatpump", "1", 2.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "heatpump", "2", None, True, Quality.RECONCILED),
            Observation(TS_DEC, "heatpump", "3", 4.0, False, Quality.RECONCILED),
        ])

        fleet = self.store.query_fleet_aggregate("heatpump", "fleet_total", TS_DEC, TS_DEC2)
        self.assertEqual([(r.load_kw, r.active_entities) for r in fleet], [(6.0, 2)])
        mean = self.store.query_fleet_aggregate("heatpump", "per_active_mean", TS_DEC, TS_DEC2)
        self.assertEqual([(r.load_kw, r.active_entities) for r in mean], [(3.0, 2)])
        cohort = self.store.query_fleet_aggregate("heatpump", "fixed_cohort", TS_DEC, TS_DEC2, cohort_before_utc=cutoff)
        self.assertEqual([(r.load_kw, r.active_entities, r.cohort_size) for r in cohort], [(2.0, 1, 2)])

        with self.assertRaises(ValueError):
            self.store.query_hierarchy_rollup("nz_emi", "total", TS_DEC, TS_DEC2, timezone="Bad/TZ")
        with self.assertRaises(ValueError):
            self.store.query_fleet_aggregate("heatpump", "bogus", TS_DEC, TS_DEC2)
        with self.assertRaises(ValueError):
            self.store.query_fleet_aggregate("heatpump", "fixed_cohort", TS_DEC, TS_DEC2)

    def test_duckdb_memory_limit_threads_and_temp_directory_configuration(self) -> None:
        with self.assertRaises(ValueError):
            DuckDbParquetStore(self.data_dir, memory_limit_mb=32)
        with self.assertRaises(ValueError):
            DuckDbParquetStore(self.data_dir, threads=0)
        bounded = DuckDbParquetStore(self.data_dir, memory_limit_mb=256, threads=1)
        self.assertEqual((bounded.memory_limit_mb, bounded.threads), (256, 1))
        with bounded.open_query_connection() as con:
            self.assertEqual(int(con.execute("SELECT current_setting('threads')").fetchone()[0]), 1)
            self.assertIn("256.0", str(con.execute("SELECT current_setting('memory_limit')").fetchone()[0]))
            self.assertFalse(bool(con.execute("SELECT current_setting('preserve_insertion_order')").fetchone()[0]))
            temp_dir = pathlib.Path(str(con.execute("SELECT current_setting('temp_directory')").fetchone()[0]))
            self.assertEqual(temp_dir.parent, self.data_dir / ".duckdb_tmp")
            self.assertTrue(temp_dir.is_dir())
        self.assertFalse(temp_dir.exists())

    def test_streaming_compaction_mid_month_and_reconciled_only_preserves_schema(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_NOV, "nz_emi", "OTA2201", None, True, Quality.RECONCILED),
                Observation(TS_DEC, "nz_emi", "OTA2201", 111.0, False, Quality.RECONCILED),
                Observation(TS_DEC2, "nz_emi", "OTA2201", 222.0, False, Quality.LIVE),
            ])
            db.upsert_covariates([
                Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 15.0, Quality.RECONCILED),
                Covariate(TS_DEC2, "nz_emi", "OTA2201", "generation_kw", 25.0, Quality.LIVE),
            ])

        summary = self.store.compact_from_sqlite(only_reconciled=True, prune_sqlite=True)
        self.assertEqual((summary.observations_compacted, summary.covariates_compacted, summary.partitions_written), (2, 1, 2))
        with StateDb(self.store.state_db_path) as db:
            remaining = db.fetch_live_observations("nz_emi", TS_NOV, TS_DEC2 + 300)
            remaining_cov = db.fetch_live_covariates("nz_emi", TS_NOV, TS_DEC2 + 300)
        self.assertEqual([r.timestamp_utc for r in remaining], [TS_DEC2])
        self.assertEqual([r.timestamp_utc for r in remaining_cov], [TS_DEC2])

        nov_part = self.store.partition_path("observations", "nz_emi", 2026, 11)
        with duckdb.connect(":memory:") as con:
            types = {
                str(r[0]): str(r[1])
                for r in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{nov_part}', hive_partitioning=false)"
                ).fetchall()
            }
        self.assertEqual(types, {
            "timestamp_utc": "BIGINT", "entity_id": "VARCHAR", "load_kw": "DOUBLE",
            "is_missing": "BOOLEAN", "quality": "VARCHAR",
        })

    def test_backfill_writer_stages_flushes_by_month_and_merges_idempotently(self) -> None:
        # Seed existing live row in Dec 2026 so we verify reconciled beats live on direct flush.
        self.store.write_observations([Observation(TS_DEC, "nz_emi", "OTA2201", 50.0, False, Quality.LIVE)])
        with self.store.open_backfill_writer() as writer:
            m1 = writer.stage_batch(
                [Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED)],
                [Covariate(TS_NOV, "nz_emi", "OTA2201", "generation_kw", 10.0, Quality.RECONCILED)],
            )
            m2 = writer.stage_batch(
                [
                    Observation(TS_DEC, "nz_emi", "OTA2201", 105.0, False, Quality.RECONCILED),
                    Observation(TS_DEC2, "nz_emi", "OTA2201", None, True, Quality.RECONCILED),
                ],
                [Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 15.0, Quality.RECONCILED)],
            )
            self.assertEqual(m1, frozenset({("nz_emi", 2026, 11)}))
            self.assertEqual(m2, frozenset({("nz_emi", 2026, 12)}))
            self.assertEqual(writer.staged_rows, 5)
            self.assertEqual(writer.flush_months([("nz_emi", 2026, 11)]), 1)
            self.assertEqual(writer.staged_months, frozenset({("nz_emi", 2026, 12)}))
            self.assertEqual(writer.staged_rows, 3)
            self.assertTrue(self.store.partition_path("observations", "nz_emi", 2026, 11).is_file())
            self.assertEqual(writer.flush_all(), 1)
            self.assertEqual((writer.staged_rows, writer.staged_months), (0, frozenset()))

        self.assertEqual(list((self.data_dir / "parquet").glob(".backfill_stage_*")), [])
        with self.store.open_query_connection() as con:
            obs = con.execute(
                "SELECT timestamp_utc, load_kw, is_missing, quality FROM v_observations ORDER BY timestamp_utc"
            ).fetchall()
            cov = con.execute(
                "SELECT timestamp_utc, name, value FROM v_covariates ORDER BY timestamp_utc"
            ).fetchall()
        self.assertEqual(obs, [
            (TS_NOV, 90.0, False, "reconciled"),
            (TS_DEC, 105.0, False, "reconciled"),
            (TS_DEC2, None, True, "reconciled"),
        ])
        self.assertEqual(cov, [(TS_NOV, "generation_kw", 10.0), (TS_DEC, "generation_kw", 15.0)])

    def test_unified_views_skip_window_when_disjoint_and_dedupe_only_overlapping_slice(self) -> None:
        ts_dec3 = TS_DEC2 + 300
        ts_jan = to_epoch_utc(datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc))
        # Seed SQLite-only first: no WINDOW needed because SQLite PK guarantees uniqueness.
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(TS_DEC, "nz_emi", "OTA2201", 50.0, False, Quality.LIVE)])
            db.upsert_covariates([Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 5.0, Quality.LIVE)])
        with self.store.open_query_connection() as con:
            plan = str(con.execute("EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[1])
            self.assertNotIn("WINDOW", plan)
            self.assertEqual(con.execute("SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[0], 1)

        # Compact into Parquet so SQLite live tables are empty: no WINDOW on obs or cov views.
        self.store.compact_from_sqlite(prune_sqlite=True)
        self.store.write_observations([
            Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(TS_DEC2, "nz_emi", "OTA2201", 110.0, False, Quality.LIVE),
            Observation(ts_dec3, "nz_emi", "OTA2201", 120.0, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(TS_NOV, "nz_emi", "OTA2201", "generation_kw", 9.0, Quality.RECONCILED),
            Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 10.0, Quality.RECONCILED),
            Covariate(TS_DEC2, "nz_emi", "OTA2201", "generation_kw", 11.0, Quality.LIVE),
            Covariate(TS_DEC2, "nz_emi", "OTA2201", "price_nzd_per_mwh", 55.0, Quality.RECONCILED),
            Covariate(ts_dec3, "nz_emi", "OTA2201", "generation_kw", 12.0, Quality.RECONCILED),
        ])
        with self.store.open_query_connection() as con:
            obs_plan = str(con.execute("EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[1])
            cov_plan = str(con.execute("EXPLAIN SELECT COUNT(timestamp_utc) FROM v_covariates").fetchone()[1])
            self.assertNotIn("WINDOW", obs_plan)
            self.assertNotIn("WINDOW", cov_plan)
            self.assertEqual(con.execute("SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[0], 4)
            self.assertEqual(con.execute("SELECT COUNT(timestamp_utc) FROM v_covariates").fetchone()[0], 5)

        # Add disjoint SQLite month (Jan 2027): still zero overlap, so no WINDOW needed.
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(ts_jan, "nz_emi", "OTA2201", 130.0, False, Quality.LIVE)])
            db.upsert_covariates([Covariate(ts_jan, "nz_emi", "OTA2201", "generation_kw", 13.0, Quality.LIVE)])
        with self.store.open_query_connection() as con:
            obs_plan = str(con.execute("EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[1])
            self.assertNotIn("WINDOW", obs_plan)
            self.assertEqual(con.execute("SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()[0], 5)

        # Add overlapping rows in Dec 2026 (TS_DEC2 only): verify before/after/overlap/disjoint all resolve cleanly.
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_DEC, "nz_emi", "OTA2201", 1.0, False, Quality.LIVE),        # loses to PQ reconciled
                Observation(TS_DEC2, "nz_emi", "OTA2201", 115.0, False, Quality.RECONCILED),  # beats PQ live
            ])
            db.upsert_covariates([
                Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 1.0, Quality.LIVE),
                Covariate(TS_DEC2, "nz_emi", "OTA2201", "generation_kw", 11.5, Quality.LIVE),  # beats PQ live (_layer=1)
            ])
        with self.store.open_query_connection() as con:
            obs = con.execute(
                "SELECT timestamp_utc, load_kw, quality FROM v_observations ORDER BY timestamp_utc"
            ).fetchall()
            cov = con.execute(
                "SELECT timestamp_utc, name, value, quality FROM v_covariates ORDER BY timestamp_utc, name"
            ).fetchall()
        self.assertEqual(obs, [
            (TS_NOV, 90.0, "reconciled"),
            (TS_DEC, 100.0, "reconciled"),
            (TS_DEC2, 115.0, "reconciled"),
            (ts_dec3, 120.0, "reconciled"),
            (ts_jan, 130.0, "live"),
        ])
        self.assertEqual(cov, [
            (TS_NOV, "generation_kw", 9.0, "reconciled"),
            (TS_DEC, "generation_kw", 10.0, "reconciled"),
            (TS_DEC2, "generation_kw", 11.5, "live"),
            (TS_DEC2, "price_nzd_per_mwh", 55.0, "reconciled"),
            (ts_dec3, "generation_kw", 12.0, "reconciled"),
            (ts_jan, "generation_kw", 13.0, "live"),
        ])

        # Also test steady-state overlap_keys == set(live_ranges) when Jan 2027 is compacted to Parquet.
        self.store.compact_from_sqlite(cutoff_utc=ts_jan + 300, prune_sqlite=True)
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(ts_jan, "nz_emi", "OTA2201", 135.0, False, Quality.RECONCILED)])
        with self.store.open_query_connection() as con:
            jan_row = con.execute(
                "SELECT load_kw, quality FROM v_observations WHERE timestamp_utc = ?", [ts_jan]
            ).fetchone()
        self.assertEqual(jan_row, (135.0, "reconciled"))

    def test_scoped_connection_prunes_partitions_skips_covariates_and_caches_schema(self) -> None:
        self.store.write_observations([
            Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA2201", 110.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "heatpump", "1", 3.5, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(TS_NOV, "nz_emi", "OTA2201", "generation_kw", 10.0),
            Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 12.0),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(TS_NOV, "nz_emi", "OTA2201", 80.0, False, Quality.LIVE)])

        # Corrupt the out-of-window Nov obs partition and another source's Dec partition:
        # a scoped Dec nz_emi connection must never touch either file.
        nov_obs = self.store.partition_path("observations", "nz_emi", 2026, 11)
        hp_dec = self.store.partition_path("observations", "heatpump", 2026, 12)
        nov_obs.write_bytes(b"corrupt-parquet")
        hp_dec.write_bytes(b"corrupt-parquet")

        # Also corrupt the Nov covariate file to confirm include_covariates=False and window pruning skip it.
        nov_cov = self.store.partition_path("covariates", "nz_emi", 2026, 11)
        nov_cov.write_bytes(b"corrupt-cov")

        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False
        ) as con:
            obs = con.execute("SELECT timestamp_utc, load_kw FROM v_observations").fetchall()
            cov = con.execute("SELECT COUNT(*) FROM v_covariates").fetchone()[0]
        self.assertEqual(obs, [(TS_DEC, 110.0)])
        self.assertEqual(cov, 0)

        # With include_covariates=True scoped to Dec, Nov corrupt cov is pruned; schema is verified & cached.
        dec_cov = self.store.partition_path("covariates", "nz_emi", 2026, 12)
        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=True
        ) as con:
            self.assertEqual(con.execute("SELECT value FROM v_covariates").fetchall(), [(12.0,)])
        self.assertIn(dec_cov, self.store._verified_cov_schemas)

        # Replacing dec_cov with a bad v1 schema invalidates the cache via (mtime_ns, size).
        with duckdb.connect(":memory:") as con:
            con.execute(
                f"COPY (SELECT {TS_DEC}::BIGINT AS timestamp_utc, 'OTA'::VARCHAR AS entity_id, "
                "10.0::DOUBLE AS generation_kw) TO "
                f"'{dec_cov}' (FORMAT PARQUET)"
            )
        with self.assertRaises(SchemaVersionError):
            self.store.open_query_connection(
                source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=True
            )

    def test_direct_sqlite_dimension_readers_and_fingerprint(self) -> None:
        self.assertEqual(self.store.read_entities("nz_emi"), ())
        self.assertEqual(self.store.read_entity_hierarchy("nz_emi"), ())
        fp0 = self.store.fingerprint_observation_store()
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), TS_NOV, TS_DEC),
                Entity("heatpump", "1", "Site 1", (), TS_DEC, TS_DEC2),
            ])
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1), date(2026, 12, 31), False),
            ])
        ents = self.store.read_entities("nz_emi")
        self.assertEqual(len(ents), 1)
        self.assertEqual((ents[0].entity_id, ents[0].metadata_dict, ents[0].first_seen_utc), ("OTA2201", {"island": "NI"}, TS_NOV))
        all_h = self.store.read_entity_hierarchy("nz_emi")
        self.assertEqual(len(all_h), 2)
        isl_h = self.store.read_entity_hierarchy("nz_emi", level="island")
        self.assertEqual(isl_h, (HierarchyEntry("nz_emi", "OTA2201", "island", "NI", date(2020, 1, 1), date(2026, 12, 31), False),))
        self.assertNotEqual(self.store.fingerprint_observation_store(), fp0)

    def test_fingerprint_ignores_empty_reader_wal_and_tracks_nonempty_wal(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
        fp_idle = self.store.fingerprint_observation_store()
        wal_path = self.store.data_dir / "state.sqlite-wal"
        self.assertFalse(wal_path.exists())
        con = sqlite3.connect(self.store.state_db_path, timeout=30.0)
        try:
            con.execute("SELECT COUNT(*) FROM entities").fetchall()
            self.assertTrue(wal_path.is_file())
            self.assertEqual(wal_path.stat().st_size, 0)
            self.assertEqual(self.store.fingerprint_observation_store(), fp_idle)
        finally:
            con.close()
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "ISL0661", "Islington")])
            self.assertGreater(wal_path.stat().st_size, 0)
            fp_wal = self.store.fingerprint_observation_store()
            self.assertNotEqual(fp_wal, fp_idle)
        self.assertNotEqual(self.store.fingerprint_observation_store(), fp_wal)

    def test_inspect_source_freshness_matches_exact_counts_across_parquet_missing_and_overlap(self) -> None:
        self.assertEqual(self.store.inspect_source_freshness(), {})
        ts_oct = to_epoch_utc(datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc))
        ts_jan = to_epoch_utc(datetime(2027, 1, 5, 0, 0, tzinfo=timezone.utc))
        ts_feb = to_epoch_utc(datetime(2027, 2, 1, 0, 0, tzinfo=timezone.utc))
        # Oct is all-missing, Nov & Dec are clean/overlap Parquet, Jan is Parquet-only, Feb is SQLite-only.
        self.store.write_observations([
            Observation(ts_oct, "nz_emi", "OTA2201", None, True, Quality.RECONCILED),
            Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(TS_DEC2, "nz_emi", "OTA2201", None, True, Quality.LIVE),
            Observation(ts_jan, "nz_emi", "OTA2201", None, True, Quality.RECONCILED),
            Observation(TS_DEC, "heatpump", "1", 3.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu"),
                Entity("nz_emi", "ISL0661", "Islington"),
                Entity("heatpump", "1", "HP1"),
            ])
            # Overlap Dec: TS_DEC duplicate live (loses), TS_DEC2 reconciled non-missing (replaces missing); Feb SQLite-only.
            db.upsert_observations([
                Observation(TS_DEC, "nz_emi", "OTA2201", 1.0, False, Quality.LIVE),
                Observation(TS_DEC2, "nz_emi", "OTA2201", 115.0, False, Quality.RECONCILED),
                Observation(ts_feb, "nz_emi", "OTA2201", 130.0, False, Quality.LIVE),
            ])
        fresh = self.store.inspect_source_freshness()
        self.assertEqual((fresh["nz_emi"].earliest_utc, fresh["nz_emi"].latest_utc, fresh["nz_emi"].observation_count, fresh["nz_emi"].entity_count), (TS_NOV, ts_feb, 4, 2))
        self.assertEqual((fresh["heatpump"].earliest_utc, fresh["heatpump"].latest_utc, fresh["heatpump"].observation_count, fresh["heatpump"].entity_count), (TS_DEC, TS_DEC, 1, 1))
        scoped = self.store.inspect_source_freshness(sources=("heatpump",))
        self.assertEqual(set(scoped), {"heatpump"})

    def test_concurrent_connections_isolate_temp_dirs_and_skip_unused_sqlite_attach(self) -> None:
        self.store.write_observations([
            Observation(TS_DEC, "nz_emi", "OTA2201", 110.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
            db.upsert_observations([Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.LIVE)])

        # Parquet-only window with include_dimensions=False skips ATTACH state_db completely.
        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False, include_dimensions=False
        ) as con1:
            dbs = {str(r[0]) for r in con1.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
            self.assertNotIn("state_db", dbs)
            td1 = pathlib.Path(str(con1.execute("SELECT current_setting('temp_directory')").fetchone()[0]))
            self.assertEqual(td1.parent, self.store.data_dir / ".duckdb_tmp")
            self.assertTrue(td1.is_dir())
            with self.store.open_query_connection(
                source="nz_emi", start_utc=TS_NOV, end_utc=TS_NOV + 300, include_covariates=False, include_dimensions=False
            ) as con2:
                dbs2 = {str(r[0]) for r in con2.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
                self.assertIn("state_db", dbs2)
                td2 = pathlib.Path(str(con2.execute("SELECT current_setting('temp_directory')").fetchone()[0]))
                self.assertNotEqual(td1, td2)
            self.assertFalse(td2.exists())
        self.assertFalse(td1.exists())

        # Concurrent spilling across two connections must never SIGSEGV or collide on temp files.
        tight = DuckDbParquetStore(self.store.data_dir, memory_limit_mb=64, threads=2)

        def _spill_query(_: int) -> int:
            with tight.open_query_connection(
                source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False, include_dimensions=False
            ) as con:
                row = con.execute(
                    "SELECT COUNT(*) FROM (SELECT i, repeat(CAST(i AS VARCHAR), 20) AS s "
                    "FROM range(300000) t(i) ORDER BY s DESC)"
                ).fetchone()
                return int(row[0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(_spill_query, range(2))), [300000, 300000])


if __name__ == "__main__":
    unittest.main()
