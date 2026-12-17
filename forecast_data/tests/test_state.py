from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest
from datetime import date

from forecast_data.models import (
    SCHEMA_VERSION,
    Covariate,
    Entity,
    HierarchyEntry,
    Observation,
    Quality,
    SchemaVersionError,
)
from forecast_data.state import BackupRecord, ReconciliationAudit, StateDb

TS0 = 1700000100
TS1 = 1700000400


class StateDbTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = pathlib.Path(self._tmp.name) / "state.sqlite"
        self.db = StateDb(self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_initializes_wal_mode_v2_schema_meta_and_expected_tables(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            mode = con.execute("PRAGMA journal_mode").fetchone()[0]
            auto_vacuum = con.execute("PRAGMA auto_vacuum").fetchone()[0]
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            ver = con.execute("SELECT value FROM schema_meta WHERE key='schema_version'").fetchone()[0]
        self.assertEqual((mode.lower(), auto_vacuum, ver), ("wal", 2, str(SCHEMA_VERSION)))
        expected = {
            "schema_meta", "live_observations", "live_covariates", "entities",
            "entity_hierarchy", "checkpoints", "reconciliation_audit", "ingest_runs", "backup_history",
        }
        self.assertTrue(expected.issubset(tables))

    def test_rejects_unversioned_v1_or_mismatched_schema_version(self) -> None:
        v1_path = pathlib.Path(self._tmp.name) / "v1.sqlite"
        with sqlite3.connect(v1_path) as con:
            con.execute("CREATE TABLE live_observations (timestamp_utc INTEGER)")
        with self.assertRaises(SchemaVersionError):
            StateDb(v1_path)

        bad_ver = pathlib.Path(self._tmp.name) / "v99.sqlite"
        with sqlite3.connect(bad_ver) as con:
            con.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("INSERT INTO schema_meta VALUES ('schema_version', '99')")
        with self.assertRaises(SchemaVersionError):
            StateDb(bad_ver)

    def test_observations_idempotent_and_reconciled_wins_over_live(self) -> None:
        live = Observation(TS0, "nz_emi", "OTA2201", 100.0, False, Quality.LIVE)
        live_upd = Observation(TS0, "nz_emi", "OTA2201", 105.0, False, Quality.LIVE)
        rec = Observation(TS0, "nz_emi", "OTA2201", 102.5, False, Quality.RECONCILED)
        missing = Observation(TS1, "nz_emi", "OTA2201", None, True, Quality.RECONCILED)

        self.db.upsert_observations([live])
        self.db.upsert_observations([live_upd])
        self.assertEqual(self.db.fetch_live_observations("nz_emi", TS0, TS1 + 300), (live_upd,))

        self.db.upsert_observations([rec, missing])
        self.db.upsert_observations([live])
        self.assertEqual(self.db.fetch_live_observations("nz_emi", TS0, TS1 + 300), (rec, missing))
        self.assertEqual(self.db.fetch_live_observations("nz_emi", TS0, TS1 + 300, quality=Quality.LIVE), ())

    def test_tall_covariates_reconciled_wins_per_metric_across_sources(self) -> None:
        c_live = Covariate(TS0, "nz_emi", "OTA2201", "generation_kw", 50.0, Quality.LIVE)
        c_rec = Covariate(TS0, "nz_emi", "OTA2201", "generation_kw", 52.0, Quality.RECONCILED)
        c_price = Covariate(TS0, "nz_emi", "OTA2201", "price_nzd_per_mwh", 81.5, Quality.LIVE)
        c_custom = Covariate(TS0, "caiso", "PGE_1", "solar_kw", 120.0, Quality.LIVE)

        self.assertEqual(self.db.upsert_covariates([c_live, c_price, c_custom]), 3)
        self.assertEqual(self.db.upsert_covariates([c_rec]), 1)
        self.assertEqual(self.db.upsert_covariates([c_live]), 1)

        nz_covs = self.db.fetch_live_covariates("nz_emi", TS0, TS1)
        self.assertEqual(nz_covs, (c_rec, c_price))
        self.assertEqual(self.db.fetch_live_covariates("nz_emi", TS0, TS1, name="generation_kw"), (c_rec,))
        self.assertEqual(self.db.fetch_live_covariates("caiso", TS0, TS1, quality=Quality.LIVE), (c_custom,))

    def test_entities_preserve_min_first_seen_and_max_last_seen(self) -> None:
        e1 = Entity("heatpump", "7", "Bristol", (("hp_type", "ASHP"),), first_seen_utc=TS1, last_seen_utc=TS1)
        e2 = Entity("heatpump", "7", "Bristol UK", (("hp_type", "ASHP"),), first_seen_utc=TS0, last_seen_utc=TS0)
        e3 = Entity("nz_emi", "OTA2201", "Otahuhu")
        self.db.upsert_entities([e1, e3])
        self.db.upsert_entities([e2])
        hpm = self.db.list_entities("heatpump")
        self.assertEqual((len(hpm), hpm[0].name, hpm[0].first_seen_utc, hpm[0].last_seen_utc), (1, "Bristol UK", TS0, TS1))
        self.assertEqual(len(self.db.list_entities()), 2)

    def test_replace_entity_hierarchy_is_source_isolated(self) -> None:
        nz1 = HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 9, 10))
        nz2 = HierarchyEntry("nz_emi", "EMB0111", "region", "Auckland", date(2020, 9, 10), include_in_parent_rollup=False)
        caiso = HierarchyEntry("caiso", "PGE_1", "tac", "PGE", date(2024, 1, 1))
        self.db.replace_entity_hierarchy("nz_emi", [nz1, nz2])
        self.db.replace_entity_hierarchy("caiso", [caiso])
        self.assertEqual(self.db.list_entity_hierarchy("nz_emi", level="region"), (nz2, nz1))

        self.db.replace_entity_hierarchy("nz_emi", [nz1])
        self.assertEqual(self.db.list_entity_hierarchy("nz_emi"), (nz1,))
        self.assertEqual(self.db.list_entity_hierarchy("caiso"), (caiso,))
        with self.assertRaises(ValueError):
            self.db.replace_entity_hierarchy("nz_emi", [caiso])

    def test_checkpoints_audits_runs_and_backups_round_trip(self) -> None:
        self.db.set_checkpoint("nz_emi", "backfill_day", "2026-12-01", "done", TS0)
        self.db.set_checkpoint("nz_emi", "backfill_day", "2026-12-02", "failed", TS1, detail="503")
        cp = self.db.get_checkpoint("nz_emi", "backfill_day", "2026-12-02")
        self.assertEqual((cp.status, cp.detail), ("failed", "503"))  # type: ignore[union-attr]
        self.assertEqual(self.db.list_completed_keys("nz_emi", "backfill_day"), frozenset({"2026-12-01"}))

        a1 = ReconciliationAudit("nz_emi", date(2026, 12, 1), TS1, 280, 8, 12.5, 1.25)
        a2 = ReconciliationAudit("caiso", date(2026, 12, 1), TS1, 100, 0, 1.0, 0.5)
        self.db.record_reconciliation_audit(a1)
        self.db.record_reconciliation_audit(a2)
        self.assertEqual(self.db.list_reconciliation_audits("nz_emi"), (a1,))
        self.assertEqual(self.db.list_reconciliation_audits(), (a2, a1))

        run_id = self.db.start_ingest_run("backfill", "nz_emi", TS0)
        self.db.finish_ingest_run(run_id, TS1, "ok", 576, "2 days")
        self.assertEqual((self.db.list_ingest_runs()[0].status, self.db.list_ingest_runs()[0].rows_written), ("ok", 576))

        rec = BackupRecord("20261205T000000Z", TS1, "gs://bkt/snap", 4, 1024, "abc123")
        self.db.record_backup(rec)
        self.assertEqual(self.db.list_backups(), (rec,))

    def test_empty_upserts_and_context_manager(self) -> None:
        self.assertEqual((self.db.upsert_observations([]), self.db.upsert_covariates([]), self.db.upsert_entities([])), (0, 0, 0))
        self.assertEqual(self.db.set_checkpoints([
            ("nz_emi", "backfill_day", "2026-12-01", "done", 1000, ""),
            ("nz_emi", "backfill_day", "2026-12-02", "done", 1005, "ok"),
        ]), 2)
        self.assertEqual(self.db.list_completed_keys("nz_emi", "backfill_day"), frozenset({"2026-12-01", "2026-12-02"}))
        with StateDb(self.db_path) as second:
            self.assertIsNone(second.get_checkpoint("heatpump", "missing", "k"))

    def test_reopen_sets_full_sync_busy_timeout_and_skips_write_lock(self) -> None:
        with StateDb(self.db_path) as second:
            sync = second._con.execute("PRAGMA synchronous").fetchone()[0]
            busy = second._con.execute("PRAGMA busy_timeout").fetchone()[0]
            self.assertEqual((sync, busy), (2, 30000))

        blocker = sqlite3.connect(self.db_path, timeout=0.2, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            with StateDb(self.db_path) as reopened:
                self.assertEqual(reopened.list_entities(), ())
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()


if __name__ == "__main__":
    unittest.main()
