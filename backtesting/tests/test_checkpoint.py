"""Boundary tests for `backtesting.checkpoint`."""
from __future__ import annotations

import pathlib
import sqlite3
import tempfile
import unittest

from backtesting.checkpoint import (
    BacktestLockError,
    CheckpointMismatchError,
    CheckpointStore,
    CompletedWorkUnit,
    InMemoryCheckpointStore,
    RunLock,
    SqliteCheckpointStore,
    WorkUnitKey,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
T0 = 1_764_547_200


def _assert_checkpoint_store_contract(test: unittest.TestCase, store: CheckpointStore) -> None:
    test.assertIsInstance(store, CheckpointStore)
    key1 = WorkUnitKey("naive", "nz_emi/network/VECTOR", 3600, 0.999, 0)
    key2 = WorkUnitKey("sarima", "nz_emi/network/VECTOR", 86400, 0.95, 1)
    unit1 = CompletedWorkUnit(key1, '{"pinball_loss": 1.25}', T0 + 10)
    unit1_v2 = CompletedWorkUnit(key1, '{"pinball_loss": 0.95}', T0 + 25)
    unit2 = CompletedWorkUnit(key2, '{"pinball_loss": 2.5, "n": 42}', T0 + 30)

    # Unknown run_id fails loud with KeyError
    with test.assertRaises(KeyError):
        store.verify_resume("missing-run", SHA_A)
    with test.assertRaises(KeyError):
        store.record_completed("missing-run", unit1)
    with test.assertRaises(KeyError):
        store.is_completed("missing-run", key1)
    with test.assertRaises(KeyError):
        store.list_completed("missing-run")

    # Init, idempotency, resume verification, and mismatch rejection
    store.init_run("run-1", SHA_A, T0)
    store.init_run("run-1", SHA_A, T0 + 999)
    store.verify_resume("run-1", SHA_A)
    with test.assertRaises(CheckpointMismatchError):
        store.init_run("run-1", SHA_B, T0)
    with test.assertRaises(CheckpointMismatchError):
        store.verify_resume("run-1", SHA_B)

    # Input validation guards
    with test.assertRaises(ValueError):
        store.init_run("../escape", SHA_A, T0)
    with test.assertRaises(ValueError):
        store.init_run("run-bad-sha", "NOT_HEX", T0)
    with test.assertRaises(ValueError):
        store.init_run("run-bad-ts", SHA_A, -1)
    with test.assertRaises(TypeError):
        store.record_completed("run-1", object())  # type: ignore[arg-type]
    with test.assertRaises(TypeError):
        store.is_completed("run-1", object())  # type: ignore[arg-type]

    # Record, is_completed, overwrite, list, and cross-run isolation
    test.assertFalse(store.is_completed("run-1", key1))
    test.assertEqual(store.list_completed("run-1"), {})
    store.record_completed("run-1", unit1)
    test.assertTrue(store.is_completed("run-1", key1))
    test.assertFalse(store.is_completed("run-1", key2))
    store.record_completed("run-1", unit1_v2)
    store.record_completed("run-1", unit2)
    listed = store.list_completed("run-1")
    test.assertEqual(listed, {key1: unit1_v2, key2: unit2})
    test.assertEqual(list(listed.keys()), [key1, key2])

    store.init_run("run-2", SHA_B, T0 + 50)
    test.assertFalse(store.is_completed("run-2", key1))
    test.assertEqual(store.list_completed("run-2"), {})


class CheckpointModelsValidationTest(unittest.TestCase):
    def test_work_unit_key_and_completed_unit_validation(self) -> None:
        key = WorkUnitKey("model_a", "nz_emi/fixed_cohort/before:1764547200", 3600, 0.99, 0)
        self.assertEqual(key.target_quantile, 0.99)
        unit = CompletedWorkUnit(key, '{"score": 3.5}', 0)
        self.assertEqual(unit.payload, {"score": 3.5})

        for bad_key in (
            ("../bad", "s", 300, 0.5, 0),
            ("", "s", 300, 0.5, 0),
            ("m", "  ", 300, 0.5, 0),
            ("m", " s ", 300, 0.5, 0),
            ("m", "s", 0, 0.5, 0),
            ("m", "s", 301, 0.5, 0),
            ("m", "s", True, 0.5, 0),
            ("m", "s", 300, 0.0, 0),
            ("m", "s", 300, 1.0, 0),
            ("m", "s", 300, float("nan"), 0),
            ("m", "s", 300, True, 0),
            ("m", "s", 300, 0.5, -1),
            ("m", "s", 300, 0.5, False),
        ):
            with self.assertRaises(ValueError):
                WorkUnitKey(*bad_key)

        with self.assertRaises(ValueError):
            CompletedWorkUnit(object(), "{}", 10)  # type: ignore[arg-type]
        for bad_json in (
            123,
            "not-json",
            "[]",
            '"text"',
            "null",
            '{"v": NaN}',
            '{"v": Infinity}',
            '{"v": -Infinity}',
        ):
            with self.assertRaises(ValueError):
                CompletedWorkUnit(key, bad_json, 10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CompletedWorkUnit(key, "{}", -1)
        with self.assertRaises(ValueError):
            CompletedWorkUnit(key, "{}", True)


class CheckpointStoreContractTest(unittest.TestCase):
    def test_in_memory_checkpoint_store_satisfies_contract(self) -> None:
        store = InMemoryCheckpointStore()
        _assert_checkpoint_store_contract(self, store)
        self.assertTrue(issubclass(CheckpointMismatchError, ValueError))

    def test_sqlite_checkpoint_store_satisfies_contract_wal_and_reopen_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = pathlib.Path(tmp) / "nested" / "checkpoints.sqlite"
            with SqliteCheckpointStore(db_path) as store:
                self.assertEqual(store.db_path, db_path)
                _assert_checkpoint_store_contract(self, store)

            # Verify WAL mode, schema_meta v1, WITHOUT ROWID tables, and persistence across reopen
            with sqlite3.connect(db_path) as raw_con:
                mode = str(raw_con.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                ver = str(raw_con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()[0])
                ddls = dict(raw_con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall())
            self.assertEqual(mode, "wal")
            self.assertEqual(ver, "1")
            for tbl in ("schema_meta", "runs", "completed_work_units"):
                self.assertIn("WITHOUT ROWID", ddls[tbl].upper())

            reopened = SqliteCheckpointStore(db_path)
            try:
                reopened.verify_resume("run-1", SHA_A)
                with self.assertRaises(CheckpointMismatchError):
                    reopened.verify_resume("run-1", SHA_B)
                key1 = WorkUnitKey("naive", "nz_emi/network/VECTOR", 3600, 0.999, 0)
                self.assertTrue(reopened.is_completed("run-1", key1))
                listed = reopened.list_completed("run-1")
                self.assertEqual(listed[key1].payload, {"pinball_loss": 0.95})
            finally:
                reopened.close()

    def test_sqlite_checkpoint_store_rejects_incompatible_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_ver = pathlib.Path(tmp) / "bad_ver.sqlite"
            with sqlite3.connect(bad_ver) as con:
                con.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
                con.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '99')")
                con.commit()
            with self.assertRaises(ValueError):
                SqliteCheckpointStore(bad_ver)

            missing_meta = pathlib.Path(tmp) / "no_meta.sqlite"
            with sqlite3.connect(missing_meta) as con:
                con.execute("CREATE TABLE stray (id INTEGER PRIMARY KEY)")
                con.commit()
            with self.assertRaises(ValueError):
                SqliteCheckpointStore(missing_meta)


class RunLockTest(unittest.TestCase):
    def test_run_lock_acquire_contention_exception_cleanup_and_reacquire(self) -> None:
        self.assertTrue(issubclass(BacktestLockError, RuntimeError))
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = pathlib.Path(tmp) / "locks" / "backtest.lock"
            lock1 = RunLock(lock_path)
            self.assertEqual(lock1.lock_path, lock_path)
            lock1.release()  # Safe no-op before acquire

            with lock1:
                self.assertTrue(lock_path.exists())
                with self.assertRaises(BacktestLockError):
                    lock1.acquire()
                with self.assertRaises(BacktestLockError):
                    with RunLock(lock_path):
                        pass

            # Released cleanly on normal exit and on exception
            with self.assertRaises(ValueError):
                with RunLock(lock_path):
                    raise ValueError("boom")
            with RunLock(lock_path) as lock_after:
                self.assertEqual(lock_after.lock_path, lock_path)


if __name__ == "__main__":
    unittest.main()
