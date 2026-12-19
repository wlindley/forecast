from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest

from forecasting.sqlite_schema import (
    FORECASTING_SCHEMA_V1,
    FORECASTING_SCHEMA_VERSION,
    ForecastingSchemaError,
    migrate_forecasting_db,
    open_forecasting_db,
    read_forecasting_schema_version,
)


def _create_v1_db(path: pathlib.Path) -> None:
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE forecasting_schema_meta (key TEXT NOT NULL PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
        CREATE TABLE active_forecaster_schedule (
            effective_from_utc INTEGER NOT NULL PRIMARY KEY,
            forecaster_id TEXT NOT NULL, model_name TEXT NOT NULL, model_version TEXT NOT NULL,
            params_json TEXT NOT NULL, artifact_id TEXT, recorded_at_utc INTEGER NOT NULL,
            reason TEXT NOT NULL DEFAULT ''
        ) WITHOUT ROWID;
        CREATE TABLE issued_forecasts (
            series_id TEXT NOT NULL, origin_utc INTEGER NOT NULL, horizon_seconds INTEGER NOT NULL,
            target_quantile REAL NOT NULL, target_utc INTEGER NOT NULL, forecaster_id TEXT NOT NULL,
            model_name TEXT NOT NULL, model_version TEXT NOT NULL, predicted_kw REAL,
            issued_at_utc INTEGER NOT NULL, is_backfill INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (series_id, origin_utc, horizon_seconds, target_quantile)
        ) WITHOUT ROWID;
        INSERT INTO forecasting_schema_meta VALUES ('schema_version', '1');
        INSERT INTO active_forecaster_schedule VALUES
            (1794038400, 'persistence@1', 'persistence', '1', '{}', NULL, 1794038400, 'seed');
        """
    )
    con.commit()
    con.close()


class SqliteSchemaMigrationTest(unittest.TestCase):

    def test_fresh_db_initializes_v2_and_migrate_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            con = open_forecasting_db(db_path)
            try:
                self.assertEqual(read_forecasting_schema_version(con), FORECASTING_SCHEMA_VERSION)
            finally:
                con.close()
            res = migrate_forecasting_db(db_path)
            self.assertTrue(res.already_current)
            self.assertEqual((res.from_version, res.to_version), (2, 2))
            self.assertIsNone(res.backup_path)

    def test_v1_opens_dual_mode_then_migrates_atomically_with_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            _create_v1_db(db_path)
            con = open_forecasting_db(db_path)
            try:
                self.assertEqual(read_forecasting_schema_version(con), FORECASTING_SCHEMA_V1)
            finally:
                con.close()

            res = migrate_forecasting_db(db_path)
            self.assertFalse(res.already_current)
            self.assertEqual((res.from_version, res.to_version, res.migrated_schedule_rows), (1, 2, 1))
            self.assertEqual(res.backup_path, db_path.with_name("forecasting.sqlite.v1.bak"))
            assert res.backup_path is not None and res.backup_path.exists()

            bak_con = sqlite3.connect(str(res.backup_path))
            try:
                self.assertEqual(read_forecasting_schema_version(bak_con), FORECASTING_SCHEMA_V1)
            finally:
                bak_con.close()

            v2_con = open_forecasting_db(db_path)
            try:
                self.assertEqual(read_forecasting_schema_version(v2_con), FORECASTING_SCHEMA_VERSION)
                rows = v2_con.execute(
                    "SELECT horizon_seconds, effective_from_utc, forecaster_id FROM active_forecaster_schedule"
                ).fetchall()
                self.assertEqual(rows, [(3600, 1794038400, "persistence@1")])
            finally:
                v2_con.close()

            res_again = migrate_forecasting_db(db_path)
            self.assertTrue(res_again.already_current)

    def test_rejects_unknown_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "forecasting.sqlite"
            con = sqlite3.connect(str(db_path))
            con.execute("CREATE TABLE forecasting_schema_meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("INSERT INTO forecasting_schema_meta VALUES ('schema_version', '99')")
            con.commit()
            con.close()
            with self.assertRaises(ForecastingSchemaError):
                migrate_forecasting_db(db_path)


if __name__ == "__main__":
    unittest.main()
