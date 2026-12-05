"""Boundary tests for `forecast_data.state` (`StateDb` over SQLite WAL)."""
from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest
from datetime import date

from forecast_data.models import (
    Entity, HeatpumpCovariate, Island, NzCovariate, NzHierarchyRow,
    Observation, Quality, ReconciliationType, Source,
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

    def test_initializes_wal_mode_and_expected_tables(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            mode = con.execute("PRAGMA journal_mode").fetchone()[0]
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(mode.lower(), "wal")
        expected = {
            "live_observations", "live_covariates", "entities", "nz_hierarchy",
            "checkpoints", "reconciliation_audit", "ingest_runs", "backup_history",
        }
        self.assertTrue(expected.issubset(tables))

    def test_observations_idempotent_and_reconciled_wins_over_live(self) -> None:
        live = Observation(TS0, Source.NZ_EMI, "OTA2201", 100.0, False, Quality.LIVE)
        live_upd = Observation(TS0, Source.NZ_EMI, "OTA2201", 105.0, False, Quality.LIVE)
        rec = Observation(TS0, Source.NZ_EMI, "OTA2201", 102.5, False, Quality.RECONCILED)
        missing = Observation(TS1, Source.NZ_EMI, "OTA2201", None, True, Quality.RECONCILED)

        self.db.upsert_observations([live])
        self.db.upsert_observations([live_upd])
        self.assertEqual(self.db.fetch_live_observations(Source.NZ_EMI, TS0, TS1 + 300), (live_upd,))

        # Reconciled overrides live; subsequent live must not downgrade reconciled.
        self.db.upsert_observations([rec, missing])
        self.db.upsert_observations([live])
        rows = self.db.fetch_live_observations(Source.NZ_EMI, TS0, TS1 + 300)
        self.assertEqual(rows, (rec, missing))
        self.assertEqual(
            self.db.fetch_live_observations(Source.NZ_EMI, TS0, TS1 + 300, quality=Quality.LIVE),
            (),
        )

    def test_covariates_reconciled_wins_for_both_sources(self) -> None:
        nz_live = NzCovariate(TS0, "OTA2201", generation_kw=50.0, price_nzd_per_mwh=80.0, quality=Quality.LIVE)
        nz_rec = NzCovariate(TS0, "OTA2201", generation_kw=52.0, price_nzd_per_mwh=81.5, is_dead=True, quality=Quality.RECONCILED)
        hp_live = HeatpumpCovariate(TS0, "42", immersion_kw=1.5, outside_temp_c=4.2, quality=Quality.LIVE)

        self.assertEqual(self.db.upsert_nz_covariates([nz_live]), 1)
        self.assertEqual(self.db.upsert_nz_covariates([nz_rec]), 1)
        self.assertEqual(self.db.upsert_nz_covariates([nz_live]), 1)
        self.assertEqual(self.db.upsert_heatpump_covariates([hp_live]), 1)

        with sqlite3.connect(self.db_path) as con:
            row = con.execute(
                "SELECT generation_kw, price_nzd_per_mwh, is_dead, quality FROM live_covariates WHERE source='nz_emi'"
            ).fetchone()
            hp_row = con.execute(
                "SELECT immersion_kw, outside_temp_c, quality FROM live_covariates WHERE source='heatpump'"
            ).fetchone()
        self.assertEqual(row, (52.0, 81.5, 1, "reconciled"))
        self.assertEqual(hp_row, (1.5, 4.2, "live"))

    def test_entities_preserve_min_first_seen_and_max_last_seen(self) -> None:
        e1 = Entity(Source.HEATPUMP, "7", "Bristol", (("hp_type", "ASHP"),), first_seen_utc=TS1, last_seen_utc=TS1)
        e2 = Entity(Source.HEATPUMP, "7", "Bristol UK", (("hp_type", "ASHP"),), first_seen_utc=TS0, last_seen_utc=TS0)
        e3 = Entity(Source.NZ_EMI, "OTA2201", "Otahuhu")
        self.db.upsert_entities([e1, e3])
        self.db.upsert_entities([e2])

        hpm = self.db.list_entities(Source.HEATPUMP)
        self.assertEqual(len(hpm), 1)
        self.assertEqual(hpm[0].name, "Bristol UK")
        self.assertEqual(hpm[0].first_seen_utc, TS0)
        self.assertEqual(hpm[0].last_seen_utc, TS1)
        self.assertEqual(len(self.db.list_entities()), 2)

    def test_replace_nz_hierarchy_atomically_replaces_and_tracks_rollup_flag(self) -> None:
        r1 = NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 9, 10))
        r2 = NzHierarchyRow("EMB0111", "ENET", Island.NI, "Auckland", ReconciliationType.EN, date(2020, 9, 10), embedded_under_poc="OTA2201")
        self.db.replace_nz_hierarchy([r1, r2])
        self.assertEqual(self.db.list_nz_hierarchy(), (r2, r1))

        # Replacing removes r2 cleanly.
        self.db.replace_nz_hierarchy([r1])
        self.assertEqual(self.db.list_nz_hierarchy(), (r1,))

    def test_checkpoints_audits_runs_and_backups_round_trip(self) -> None:
        self.db.set_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-01", "done", TS0)
        self.db.set_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-02", "failed", TS1, detail="503")
        cp = self.db.get_checkpoint(Source.NZ_EMI, "backfill_day", "2026-12-02")
        self.assertIsNotNone(cp)
        self.assertEqual((cp.status, cp.detail), ("failed", "503"))
        self.assertEqual(self.db.list_completed_keys(Source.NZ_EMI, "backfill_day"), frozenset({"2026-12-01"}))

        audit = ReconciliationAudit(date(2026, 12, 1), TS1, 280, 8, 12.5, 1.25)
        self.db.record_reconciliation_audit(audit)
        self.assertEqual(self.db.list_reconciliation_audits(), (audit,))

        run_id = self.db.start_ingest_run("backfill", "nz_emi", TS0)
        self.db.finish_ingest_run(run_id, TS1, "ok", 576, "2 days")
        runs = self.db.list_ingest_runs()
        self.assertEqual((runs[0].run_id, runs[0].status, runs[0].rows_written), (run_id, "ok", 576))

        rec = BackupRecord("20261205T000000Z", TS1, "gs://bkt/snap", 4, 1024, "abc123")
        self.db.record_backup(rec)
        self.assertEqual(self.db.list_backups(), (rec,))

    def test_empty_upserts_and_context_manager(self) -> None:
        self.assertEqual(self.db.upsert_observations([]), 0)
        self.assertEqual(self.db.upsert_nz_covariates([]), 0)
        self.assertEqual(self.db.upsert_heatpump_covariates([]), 0)
        self.assertEqual(self.db.upsert_entities([]), 0)
        with StateDb(self.db_path) as second:
            self.assertIsNone(second.get_checkpoint(Source.HEATPUMP, "missing", "k"))


if __name__ == "__main__":
    unittest.main()
