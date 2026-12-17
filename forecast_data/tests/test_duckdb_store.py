from __future__ import annotations

import concurrent.futures
import gc
import os
import pathlib
import shutil
import sqlite3
import stat
import tempfile
import unittest
from datetime import date, datetime, timezone
from typing import Any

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
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore,
    ScopedDuckDbConnection,
    _table_live_ranges,
)


def _one(con: ScopedDuckDbConnection, sql: str) -> tuple[Any, ...]:
    row = con.execute(sql).fetchone()
    assert row is not None
    return row


def _restore_tree_perms(root: pathlib.Path) -> None:
    if not root.exists():
        return
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for name in dirnames:
            os.chmod(pathlib.Path(dirpath) / name, 0o755)
        for name in filenames:
            os.chmod(pathlib.Path(dirpath) / name, 0o644)

TS_NOV = to_epoch_utc(datetime(2026, 11, 30, 11, 0, tzinfo=timezone.utc))
TS_DEC = to_epoch_utc(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc))
TS_DEC2 = TS_DEC + 300


class _CountingStore(DuckDbParquetStore):
    def __init__(self, data_dir: pathlib.Path) -> None:
        super().__init__(data_dir)
        self.query_con_calls = 0

    def open_query_connection(
        self, *, source: str | None = None, start_utc: int | None = None,
        end_utc: int | None = None, include_covariates: bool = True, include_dimensions: bool = True,
    ) -> ScopedDuckDbConnection:
        self.query_con_calls += 1
        return super().open_query_connection(
            source=source, start_utc=start_utc, end_utc=end_utc,
            include_covariates=include_covariates, include_dimensions=include_dimensions,
        )


class DuckDbParquetStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)
        self.store = DuckDbParquetStore(self.data_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_store_opens_clean_views(self) -> None:
        with self.store.open_query_connection() as con:
            self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_observations")[0], 0)
            self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_covariates")[0], 0)
            self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_entities")[0], 0)
            self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_entity_hierarchy")[0], 0)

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

    def test_duckdb_memory_limit_threads_and_temp_directory_configuration(self) -> None:
        with self.assertRaises(ValueError):
            DuckDbParquetStore(self.data_dir, memory_limit_mb=32)
        with self.assertRaises(ValueError):
            DuckDbParquetStore(self.data_dir, threads=0)
        bounded = DuckDbParquetStore(self.data_dir, memory_limit_mb=256, threads=1)
        self.assertEqual((bounded.memory_limit_mb, bounded.threads), (256, 1))
        with bounded.open_query_connection() as con:
            self.assertEqual(int(_one(con, "SELECT current_setting('threads')")[0]), 1)
            self.assertIn("256.0", str(_one(con, "SELECT current_setting('memory_limit')")[0]))
            self.assertFalse(bool(_one(con, "SELECT current_setting('preserve_insertion_order')")[0]))
            temp_dir = pathlib.Path(str(_one(con, "SELECT current_setting('temp_directory')")[0]))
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
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(TS_DEC, "nz_emi", "OTA2201", 50.0, False, Quality.LIVE)])
            db.upsert_covariates([Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 5.0, Quality.LIVE)])
        with self.store.open_query_connection() as con:
            plan = str(_one(con, "EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations")[1])
            self.assertNotIn("WINDOW", plan)
            self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 1)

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
            obs_plan = str(_one(con, "EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations")[1])
            cov_plan = str(_one(con, "EXPLAIN SELECT COUNT(timestamp_utc) FROM v_covariates")[1])
            self.assertNotIn("WINDOW", obs_plan)
            self.assertNotIn("WINDOW", cov_plan)
            self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 4)
            self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_covariates")[0], 5)

        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([Observation(ts_jan, "nz_emi", "OTA2201", 130.0, False, Quality.LIVE)])
            db.upsert_covariates([Covariate(ts_jan, "nz_emi", "OTA2201", "generation_kw", 13.0, Quality.LIVE)])
        with self.store.open_query_connection() as con:
            obs_plan = str(_one(con, "EXPLAIN SELECT COUNT(timestamp_utc) FROM v_observations")[1])
            self.assertNotIn("WINDOW", obs_plan)
            self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 5)

        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_DEC, "nz_emi", "OTA2201", 1.0, False, Quality.LIVE),
                Observation(TS_DEC2, "nz_emi", "OTA2201", 115.0, False, Quality.RECONCILED),
            ])
            db.upsert_covariates([
                Covariate(TS_DEC, "nz_emi", "OTA2201", "generation_kw", 1.0, Quality.LIVE),
                Covariate(TS_DEC2, "nz_emi", "OTA2201", "generation_kw", 11.5, Quality.LIVE),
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

        nov_obs = self.store.partition_path("observations", "nz_emi", 2026, 11)
        hp_dec = self.store.partition_path("observations", "heatpump", 2026, 12)
        nov_obs.write_bytes(b"corrupt-parquet")
        hp_dec.write_bytes(b"corrupt-parquet")

        nov_cov = self.store.partition_path("covariates", "nz_emi", 2026, 11)
        nov_cov.write_bytes(b"corrupt-cov")

        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False
        ) as con:
            obs = con.execute("SELECT timestamp_utc, load_kw FROM v_observations").fetchall()
            cov = _one(con, "SELECT COUNT(*) FROM v_covariates")[0]
        self.assertEqual(obs, [(TS_DEC, 110.0)])
        self.assertEqual(cov, 0)

        dec_cov = self.store.partition_path("covariates", "nz_emi", 2026, 12)
        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=True
        ) as con:
            self.assertEqual(con.execute("SELECT value FROM v_covariates").fetchall(), [(12.0,)])
        self.assertIn(dec_cov, self.store.verified_covariate_paths)
        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=True
        ) as con:
            self.assertEqual(con.execute("SELECT value FROM v_covariates").fetchall(), [(12.0,)])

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

    def test_table_live_ranges_index_seeks_gaps_boundaries_and_scoping(self) -> None:
        ts_2025_jan = to_epoch_utc(datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc))
        ts_nov_end = to_epoch_utc(datetime(2026, 11, 30, 23, 55, tzinfo=timezone.utc))
        ts_dec_start = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        ts_dec_end = to_epoch_utc(datetime(2026, 12, 31, 23, 55, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            with sqlite3.connect(self.store.state_db_path) as con:
                self.assertEqual(_table_live_ranges(con, "live_observations"), {})
            db.upsert_observations([
                Observation(ts_2025_jan, "nz_emi", "OTA", 10.0, False, Quality.LIVE),
                Observation(TS_NOV, "nz_emi", "OTA", 20.0, False, Quality.LIVE),
                Observation(ts_nov_end, "nz_emi", "OTA", 30.0, False, Quality.LIVE),
                Observation(ts_dec_start, "nz_emi", "OTA", 40.0, False, Quality.LIVE),
                Observation(ts_dec_end, "nz_emi", "OTA", 50.0, False, Quality.LIVE),
                Observation(TS_DEC, "heatpump", "1", 5.0, False, Quality.LIVE),
            ])
            db.upsert_covariates([Covariate(ts_nov_end, "nz_emi", "OTA", "generation_kw", 1.0, Quality.LIVE)])
        executed: list[str] = []
        with sqlite3.connect(self.store.state_db_path) as con:
            con.set_trace_callback(executed.append)
            full = _table_live_ranges(con, "live_observations")
            scoped = _table_live_ranges(con, "live_observations", source="nz_emi", start_utc=ts_nov_end, end_utc=ts_dec_end)
            empty_win = _table_live_ranges(con, "live_observations", source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC)
            cov = _table_live_ranges(con, "live_covariates")
            con.set_trace_callback(None)
            self.assertEqual(full, {
                ("heatpump", 2026, 12): (TS_DEC, TS_DEC),
                ("nz_emi", 2025, 1): (ts_2025_jan, ts_2025_jan),
                ("nz_emi", 2026, 11): (TS_NOV, ts_nov_end),
                ("nz_emi", 2026, 12): (ts_dec_start, ts_dec_end),
            })
            self.assertEqual(scoped, {
                ("nz_emi", 2026, 11): (ts_nov_end, ts_nov_end),
                ("nz_emi", 2026, 12): (ts_dec_start, ts_dec_start),
            })
            self.assertEqual(empty_win, {})
            self.assertEqual(cov, {("nz_emi", 2026, 11): (ts_nov_end, ts_nov_end)})
            self.assertTrue(executed)
            for sql in executed:
                self.assertNotIn("strftime", sql.lower())
                plan = " ".join(str(r[3]) for r in con.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall())
                self.assertIn("COVERING INDEX", plan, f"expected covering index seek for: {sql} -> {plan}")

    def test_inspect_source_freshness_matches_exact_counts_across_parquet_missing_and_overlap(self) -> None:
        self.assertEqual(self.store.inspect_source_freshness(), {})
        ts_oct = to_epoch_utc(datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc))
        ts_jan = to_epoch_utc(datetime(2027, 1, 5, 0, 0, tzinfo=timezone.utc))
        ts_feb = to_epoch_utc(datetime(2027, 2, 1, 0, 0, tzinfo=timezone.utc))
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

    def test_freshness_same_month_disjoint_and_clean_edge_missing_bounds(self) -> None:
        t_nov_miss = to_epoch_utc(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc))
        t_dec01 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        t_dec10 = to_epoch_utc(datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))
        t_dec12 = to_epoch_utc(datetime(2026, 12, 12, 0, 0, tzinfo=timezone.utc))
        t_dec15 = to_epoch_utc(datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc))
        t_dec16 = to_epoch_utc(datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc))
        self.store.write_observations([
            Observation(t_nov_miss, "nz_emi", "OTA", None, True, Quality.RECONCILED),
            Observation(TS_NOV, "nz_emi", "OTA", 90.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA", 100.0, False, Quality.RECONCILED),
            Observation(t_dec15, "heatpump", "1", 3.0, False, Quality.RECONCILED),
            Observation(t_dec16, "heatpump", "1", 4.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(t_dec10, "nz_emi", "OTA", 110.0, False, Quality.LIVE),
                Observation(t_dec12, "nz_emi", "OTA", None, True, Quality.LIVE),
                Observation(t_dec01, "heatpump", "1", 2.0, False, Quality.LIVE),
                Observation(t_dec01, "caiso", "P1", 500.0, False, Quality.LIVE),
                Observation(t_dec10, "caiso", "P1", None, True, Quality.LIVE),
            ])
        counting = _CountingStore(self.data_dir)
        fresh = counting.inspect_source_freshness()
        self.assertEqual(counting.query_con_calls, 0)
        self.assertEqual((fresh["nz_emi"].earliest_utc, fresh["nz_emi"].latest_utc, fresh["nz_emi"].observation_count), (TS_NOV, t_dec10, 3))
        self.assertEqual((fresh["heatpump"].earliest_utc, fresh["heatpump"].latest_utc, fresh["heatpump"].observation_count), (t_dec01, t_dec16, 3))
        self.assertEqual((fresh["caiso"].earliest_utc, fresh["caiso"].latest_utc, fresh["caiso"].observation_count), (t_dec01, t_dec01, 1))

    def test_freshness_partial_overlap_precedence_missing_replacement_and_multi_source(self) -> None:
        t_dec01 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        t_dec2_b = TS_DEC + 600
        t_dec04 = to_epoch_utc(datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc))
        t_dec05 = to_epoch_utc(datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc))
        t_dec06 = to_epoch_utc(datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))
        t_dec10 = to_epoch_utc(datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc))
        t_dec11 = to_epoch_utc(datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc))
        self.store.write_observations([
            Observation(t_dec01, "nz_emi", "OTA", 80.0, False, Quality.RECONCILED),
            Observation(TS_DEC, "nz_emi", "OTA", 100.0, False, Quality.RECONCILED),
            Observation(TS_DEC2, "nz_emi", "OTA", None, True, Quality.LIVE),
            Observation(t_dec2_b, "nz_emi", "OTA", None, True, Quality.RECONCILED),
            Observation(t_dec05, "heatpump", "1", 3.0, False, Quality.LIVE),
            Observation(t_dec06, "heatpump", "1", 4.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_observations([
                Observation(TS_DEC, "nz_emi", "OTA", 1.0, False, Quality.LIVE),
                Observation(TS_DEC2, "nz_emi", "OTA", 115.0, False, Quality.RECONCILED),
                Observation(t_dec2_b, "nz_emi", "OTA", 50.0, False, Quality.LIVE),
                Observation(t_dec10, "nz_emi", "OTA", 120.0, False, Quality.LIVE),
                Observation(t_dec11, "nz_emi", "OTA", None, True, Quality.LIVE),
                Observation(t_dec04, "heatpump", "1", 2.0, False, Quality.LIVE),
                Observation(t_dec05, "heatpump", "1", 3.5, False, Quality.LIVE),
            ])
        counting = _CountingStore(self.data_dir)
        fresh = counting.inspect_source_freshness()
        self.assertEqual(counting.query_con_calls, 0)
        with self.store.open_query_connection() as con:
            truth = {
                str(r[0]): (int(r[1]), int(r[2]), int(r[3]))
                for r in con.execute(
                    "SELECT source, MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) "
                    "FROM v_observations WHERE NOT is_missing GROUP BY source"
                ).fetchall()
            }
        self.assertEqual((fresh["nz_emi"].earliest_utc, fresh["nz_emi"].latest_utc, fresh["nz_emi"].observation_count), truth["nz_emi"])
        self.assertEqual((fresh["heatpump"].earliest_utc, fresh["heatpump"].latest_utc, fresh["heatpump"].observation_count), truth["heatpump"])
        self.assertEqual(truth["nz_emi"], (t_dec01, t_dec10, 4))
        self.assertEqual(truth["heatpump"], (t_dec04, t_dec06, 3))

    def test_concurrent_connections_isolate_temp_dirs_and_skip_unused_sqlite_attach(self) -> None:
        self.store.write_observations([
            Observation(TS_DEC, "nz_emi", "OTA2201", 110.0, False, Quality.RECONCILED),
        ])
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
            db.upsert_observations([Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.LIVE)])

        with self.store.open_query_connection(
            source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False, include_dimensions=False
        ) as con1:
            dbs = {str(r[0]) for r in con1.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
            self.assertNotIn("state_db", dbs)
            td1 = pathlib.Path(str(_one(con1, "SELECT current_setting('temp_directory')")[0]))
            self.assertEqual(td1.parent, self.store.data_dir / ".duckdb_tmp")
            self.assertTrue(td1.is_dir())
            with self.store.open_query_connection(
                source="nz_emi", start_utc=TS_NOV, end_utc=TS_NOV + 300, include_covariates=False, include_dimensions=False
            ) as con2:
                dbs2 = {str(r[0]) for r in con2.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
                self.assertIn("state_db", dbs2)
                td2 = pathlib.Path(str(_one(con2, "SELECT current_setting('temp_directory')")[0]))
                self.assertNotEqual(td1, td2)
            self.assertFalse(td2.exists())
        self.assertFalse(td1.exists())

        tight = DuckDbParquetStore(self.store.data_dir, memory_limit_mb=64, threads=2)

        def _spill_query(_: int) -> int:
            with tight.open_query_connection(
                source="nz_emi", start_utc=TS_DEC, end_utc=TS_DEC2, include_covariates=False, include_dimensions=False
            ) as con:
                row = _one(
                    con,
                    "SELECT COUNT(*) FROM (SELECT i, repeat(CAST(i AS VARCHAR), 20) AS s "
                    "FROM range(300000) t(i) ORDER BY s DESC)",
                )
                return int(row[0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(_spill_query, range(2))), [300000, 300000])

    def _seed_ro_wal_store(self, root: pathlib.Path, *, keep_uncheckpointed_wal: bool) -> None:
        writer_store = DuckDbParquetStore(root)
        writer_store.write_observations([
            Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
        ])
        seed_dir = self.data_dir / f"_seed_{root.name}"
        seed_dir.mkdir(exist_ok=True)
        seed_db = seed_dir / "state.sqlite"
        with StateDb(seed_db) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), TS_NOV, TS_DEC)])
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
            ])
            db.upsert_observations([
                Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.LIVE),
            ])
        if not keep_uncheckpointed_wal:
            shutil.copyfile(seed_db, writer_store.state_db_path)
            return
        with StateDb(seed_db) as live_db:
            live_db.upsert_observations([
                Observation(TS_DEC2, "nz_emi", "OTA2201", 115.0, False, Quality.LIVE),
            ])
            live_db.upsert_entities([Entity("nz_emi", "ISL0661", "Islington", (), TS_DEC2, TS_DEC2)])
            shutil.copyfile(seed_db, writer_store.state_db_path)
            shutil.copyfile(seed_dir / "state.sqlite-wal", root / "state.sqlite-wal")

    def _harden_ro(self, root: pathlib.Path, *, wal_mode: int | None = 0o444) -> None:
        os.chmod(root / "state.sqlite", 0o444)
        wal = root / "state.sqlite-wal"
        if wal.exists() and wal_mode is not None:
            os.chmod(wal, wal_mode)
        os.chmod(root, 0o555)

    def test_read_only_wal_dir_with_readable_wal_serves_all_read_paths(self) -> None:
        ro_dir = self.data_dir / "ro_with_wal"
        ro_dir.mkdir()
        self._seed_ro_wal_store(ro_dir, keep_uncheckpointed_wal=True)
        self.assertGreater((ro_dir / "state.sqlite-wal").stat().st_size, 0)
        before_entries = sorted(p.name for p in ro_dir.iterdir())
        try:
            self._harden_ro(ro_dir, wal_mode=0o444)
            ro_store = DuckDbParquetStore(ro_dir)
            with ro_store.open_query_connection() as con:
                obs = con.execute(
                    "SELECT timestamp_utc, load_kw, quality FROM v_observations ORDER BY timestamp_utc"
                ).fetchall()
                ents_v = con.execute("SELECT entity_id FROM v_entities ORDER BY entity_id").fetchall()
                hier_v = con.execute("SELECT entity_id, group_key FROM v_entity_hierarchy").fetchall()
            self.assertEqual(obs, [(TS_NOV, 90.0, "reconciled"), (TS_DEC, 100.0, "live"), (TS_DEC2, 115.0, "live")])
            self.assertEqual(ents_v, [("ISL0661",), ("OTA2201",)])
            self.assertEqual(hier_v, [("OTA2201", "NZ")])
            self.assertEqual([e.entity_id for e in ro_store.read_entities("nz_emi")], ["ISL0661", "OTA2201"])
            hier = ro_store.read_entity_hierarchy("nz_emi")
            self.assertEqual([(h.entity_id, h.group_key) for h in hier], [("OTA2201", "NZ")])
            fresh = ro_store.inspect_source_freshness()["nz_emi"]
            self.assertEqual((fresh.earliest_utc, fresh.latest_utc, fresh.observation_count, fresh.entity_count), (TS_NOV, TS_DEC2, 3, 2))
            staged = ro_store.staged_sqlite_path
            assert staged is not None
            self.assertNotEqual(staged.parent, ro_dir)
            self.assertTrue(staged.parent.name.startswith("forecast_sqlite_ro_"))
            self.assertEqual(stat.S_IMODE(staged.stat().st_mode), 0o600)
            self.assertEqual(sorted(p.name for p in ro_dir.iterdir()), before_entries)
            ro_store.close()
            self.assertIsNone(ro_store.staged_sqlite_path)
            self.assertFalse(staged.parent.exists())
        finally:
            _restore_tree_perms(ro_dir)

    def test_read_only_wal_dir_with_unreadable_and_missing_wal_uses_checkpointed_rows(self) -> None:
        cases: tuple[tuple[str, bool, int | None], ...] = (
            ("ro_unreadable_wal", True, 0o000),
            ("ro_missing_wal", False, None),
        )
        for name, keep_wal, wal_mode in cases:
            ro_dir = self.data_dir / name
            ro_dir.mkdir()
            self._seed_ro_wal_store(ro_dir, keep_uncheckpointed_wal=keep_wal)
            if not keep_wal:
                self.assertFalse((ro_dir / "state.sqlite-wal").exists())
            try:
                self._harden_ro(ro_dir, wal_mode=wal_mode)
                ro_store = DuckDbParquetStore(ro_dir)
                with ro_store.open_query_connection() as con:
                    obs = con.execute("SELECT timestamp_utc, load_kw FROM v_observations ORDER BY timestamp_utc").fetchall()
                self.assertEqual(obs, [(TS_NOV, 90.0), (TS_DEC, 100.0)])
                self.assertEqual([e.entity_id for e in ro_store.read_entities("nz_emi")], ["OTA2201"])
                self.assertEqual(len(ro_store.read_entity_hierarchy("nz_emi")), 1)
                fresh = ro_store.inspect_source_freshness()
                self.assertEqual((fresh["nz_emi"].observation_count, fresh["nz_emi"].entity_count), (2, 1))
                ro_store.close()
            finally:
                _restore_tree_perms(ro_dir)

    def test_read_only_sqlite_cache_reuse_invalidation_fast_path_and_cleanup(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
        self.assertEqual(len(self.store.read_entities("nz_emi")), 1)
        self.assertIsNone(self.store.staged_sqlite_path)

        ro_dir = self.data_dir / "ro_cache"
        ro_dir.mkdir()
        self._seed_ro_wal_store(ro_dir, keep_uncheckpointed_wal=False)
        try:
            self._harden_ro(ro_dir, wal_mode=None)
            ro_store = DuckDbParquetStore(ro_dir)
            self.assertEqual([e.entity_id for e in ro_store.read_entities("nz_emi")], ["OTA2201"])
            p1 = ro_store.staged_sqlite_path
            assert p1 is not None
            stat1 = p1.stat()

            def _read_once(_: int) -> tuple[pathlib.Path | None, int]:
                count = len(ro_store.read_entities("nz_emi"))
                return ro_store.staged_sqlite_path, count

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(_read_once, range(4)))
            self.assertEqual(results, [(p1, 1)] * 4)
            with ro_store.open_query_connection() as con:
                self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_observations")[0], 2)
            self.assertEqual(ro_store.staged_sqlite_path, p1)
            self.assertEqual((p1.stat().st_ino, p1.stat().st_mtime_ns), (stat1.st_ino, stat1.st_mtime_ns))

            _restore_tree_perms(ro_dir)
            with StateDb(ro_dir / "state.sqlite") as db:
                db.upsert_entities([Entity("nz_emi", "ISL0661", "Islington")])
            st_db = (ro_dir / "state.sqlite").stat()
            os.utime(ro_dir / "state.sqlite", ns=(st_db.st_atime_ns, st_db.st_mtime_ns + 1_000_000))
            self._harden_ro(ro_dir, wal_mode=None)

            self.assertEqual([e.entity_id for e in ro_store.read_entities("nz_emi")], ["ISL0661", "OTA2201"])
            p2 = ro_store.staged_sqlite_path
            assert p2 is not None
            self.assertNotEqual(p2, p1)
            self.assertFalse(p1.parent.exists())

            staged_dir = p2.parent
            del ro_store
            gc.collect()
            self.assertFalse(staged_dir.exists())
        finally:
            _restore_tree_perms(ro_dir)

    def test_read_only_sqlite_propagates_v1_schema_and_corruption_without_leaks(self) -> None:
        bad_dir = self.data_dir / "ro_corrupt"
        bad_dir.mkdir()
        (bad_dir / "state.sqlite").write_bytes(b"not-a-valid-sqlite-file")
        try:
            self._harden_ro(bad_dir, wal_mode=None)
            ro_store = DuckDbParquetStore(bad_dir)
            with self.assertRaises(sqlite3.DatabaseError):
                ro_store.read_entities("nz_emi")
            self.assertIsNone(ro_store.staged_sqlite_path)
        finally:
            _restore_tree_perms(bad_dir)

        v1_dir = self.data_dir / "ro_v1"
        v1_dir.mkdir()
        with sqlite3.connect(v1_dir / "state.sqlite") as con:
            con.execute("CREATE TABLE live_observations (timestamp_utc INTEGER)")
        try:
            self._harden_ro(v1_dir, wal_mode=None)
            ro_store = DuckDbParquetStore(v1_dir)
            with self.assertRaises(SchemaVersionError):
                ro_store.open_query_connection()
            self.assertIsNone(ro_store.staged_sqlite_path)
        finally:
            _restore_tree_perms(v1_dir)

    def test_read_only_open_connection_survives_sqlite_refresh_and_cleans_up_on_close(self) -> None:
        ro_dir = self.data_dir / "ro_in_flight"
        ro_dir.mkdir()
        self._seed_ro_wal_store(ro_dir, keep_uncheckpointed_wal=False)
        try:
            self._harden_ro(ro_dir, wal_mode=None)
            ro_store = DuckDbParquetStore(ro_dir)
            with ro_store.open_query_connection(source="nz_emi") as con:
                p1 = ro_store.staged_sqlite_path
                assert p1 is not None
                _restore_tree_perms(ro_dir)
                with StateDb(ro_dir / "state.sqlite") as db:
                    db.upsert_entities([Entity("nz_emi", "ISL0661", "Islington")])
                st_db = (ro_dir / "state.sqlite").stat()
                os.utime(ro_dir / "state.sqlite", ns=(st_db.st_atime_ns, st_db.st_mtime_ns + 1_000_000))
                self._harden_ro(ro_dir, wal_mode=None)

                spans = ro_store.prepare_hierarchy_map(
                    con, "nz_emi", "total", tz="Pacific/Auckland",
                    start_utc=TS_NOV, end_utc=TS_DEC2 + 300, keys=("NZ",),
                )
                self.assertEqual(len(spans), 1)
                p2 = ro_store.staged_sqlite_path
                assert p2 is not None
                self.assertNotEqual(p2, p1)
                self.assertTrue(p1.parent.exists())
                self.assertEqual(_one(con, "SELECT COUNT(*) FROM v_observations")[0], 2)

            self.assertFalse(p1.parent.exists())
            self.assertTrue(p2.parent.exists())
            ro_store.close()
            self.assertFalse(p2.parent.exists())
        finally:
            _restore_tree_perms(ro_dir)

    def test_writable_duckdb_queries_attach_isolated_snapshot_not_live_sqlite(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
            db.upsert_observations([Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.LIVE)])
            with self.store.open_query_connection() as con:
                dbs = dict((str(r[1]), str(r[2])) for r in con.execute("PRAGMA database_list").fetchall())
                self.assertIn("state_db", dbs)
                attached = pathlib.Path(dbs["state_db"])
                self.assertNotEqual(attached.resolve(), self.store.state_db_path.resolve())
                self.assertNotEqual(attached.stat().st_ino, self.store.state_db_path.stat().st_ino)
                self.assertEqual(attached, self.store.duckdb_staged_sqlite_path)
                self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 1)

            db.upsert_observations([Observation(TS_DEC2, "nz_emi", "OTA2201", 120.0, False, Quality.LIVE)])
            with self.store.open_query_connection() as con2:
                self.assertEqual(_one(con2, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 2)

        staged = self.store.duckdb_staged_sqlite_path
        assert staged is not None
        self.store.close()
        self.assertIsNone(self.store.duckdb_staged_sqlite_path)
        self.assertFalse(staged.parent.exists())

    def test_interleaved_state_db_writes_duckdb_reads_and_compaction_preserve_integrity(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu")])
            db.upsert_observations([
                Observation(TS_NOV, "nz_emi", "OTA2201", 90.0, False, Quality.RECONCILED),
                Observation(TS_DEC, "nz_emi", "OTA2201", 100.0, False, Quality.LIVE),
            ])
            fresh = self.store.inspect_source_freshness()["nz_emi"]
            self.assertEqual(fresh.observation_count, 2)
            summary = self.store.compact_from_sqlite(cutoff_utc=TS_DEC, prune_sqlite=True)
            self.assertEqual(summary.observations_compacted, 1)
            db.upsert_observations([Observation(TS_DEC2, "nz_emi", "OTA2201", 110.0, False, Quality.LIVE)])
            with self.store.open_query_connection() as con:
                self.assertEqual(_one(con, "SELECT COUNT(timestamp_utc) FROM v_observations")[0], 3)

        with sqlite3.connect(self.store.state_db_path) as check_con:
            self.assertEqual(check_con.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
        self.store.close()


if __name__ == "__main__":
    unittest.main()
