from __future__ import annotations

import contextlib
import json
import pathlib
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone

from forecast_data.backup import (
    BackupManifest,
    BackupService,
    BackupVerificationError,
    validate_bucket_uri,
    validate_snapshot_id,
)
from forecast_data.models import Entity, Observation, Quality, to_epoch_utc
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_common.testing import FakeClock
from forecast_data.tests.fakes import FakeObjectStore

_BUCKET = "gs://test-forecast-bucket"


def _seed_store(data_dir: pathlib.Path, *, load_kw: float = 42.5) -> None:
    ts_old = to_epoch_utc(datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc))
    ts_live = to_epoch_utc(datetime(2026, 12, 5, 2, 0, tzinfo=timezone.utc))
    with StateDb(data_dir / "state.sqlite") as db:
        db.upsert_entities([Entity("nz_emi", "OTA2201", "Otahuhu", (("island", "NI"),), ts_old, ts_live)])
        db.upsert_observations([
            Observation(ts_old, "nz_emi", "OTA2201", load_kw, False, Quality.RECONCILED),
            Observation(ts_live, "nz_emi", "OTA2201", load_kw + 1.0, False, Quality.LIVE),
        ])


def _seed_forecasting_db(data_dir: pathlib.Path, marker: str = "persistence@1") -> None:
    db_path = data_dir / "forecasting.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(db_path)) as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("CREATE TABLE IF NOT EXISTS markers (id INTEGER PRIMARY KEY, label TEXT NOT NULL)")
        con.execute("INSERT OR REPLACE INTO markers (id, label) VALUES (1, ?)", (marker,))
        con.commit()


def _read_forecasting_marker(data_dir: pathlib.Path) -> str:
    with contextlib.closing(sqlite3.connect(data_dir / "forecasting.sqlite")) as con:
        row = con.execute("SELECT label FROM markers WHERE id = 1").fetchone()
    assert row is not None
    return str(row[0])


class BackupValidationTest(unittest.TestCase):
    def test_validate_bucket_uri_and_snapshot_id(self) -> None:
        self.assertEqual(validate_bucket_uri("gs://my-bucket-1/"), "gs://my-bucket-1")
        self.assertEqual(validate_bucket_uri("gs://my-bucket/prod/v1/"), "gs://my-bucket/prod/v1")
        for bad in ("", "s3://bucket", "gs://", "gs://Bad_Bucket", "gs://ok/../escape", "gs://ok/a b"):
            with self.assertRaises(ValueError):
                validate_bucket_uri(bad)
        self.assertEqual(validate_snapshot_id("latest"), "latest")
        self.assertEqual(validate_snapshot_id("20261205T030000Z"), "20261205T030000Z")
        for bad_id in ("", "../bad", "a/b", "bad id"):
            with self.assertRaises(ValueError):
                validate_snapshot_id(bad_id)


class BackupServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.src_dir = self.root / "src_data"
        self.dst_dir = self.root / "dst_data"
        self.clock = FakeClock(datetime(2026, 12, 5, 3, 30, 0, tzinfo=timezone.utc))
        self.obj = FakeObjectStore()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _service(self, data_dir: pathlib.Path) -> BackupService:
        return BackupService(DuckDbParquetStore(data_dir), self.obj, self.clock)

    def test_backup_compacts_writes_manifest_syncs_and_records_history(self) -> None:
        _seed_store(self.src_dir)
        res = self._service(self.src_dir).backup(_BUCKET, compact=True, buffer_hours=48)
        self.assertEqual(res.snapshot_id, "20261205T033000Z")
        self.assertEqual(res.compacted_observations, 1)
        self.assertEqual(res.file_count, 2)
        self.assertIn(f"{_BUCKET}/latest.json", self.obj.objects)
        manifest_key = f"{_BUCKET}/snapshots/{res.snapshot_id}/manifest.json"
        self.assertIn(manifest_key, self.obj.objects)
        manifest = BackupManifest.from_json_bytes(self.obj.objects[manifest_key])
        self.assertEqual(manifest.file_count, 2)
        self.assertEqual({e.rel_path for e in manifest.files}, {
            "state.sqlite",
            "parquet/observations/source=nz_emi/year=2026/month=11/part.parquet",
        })
        with StateDb(self.src_dir / "state.sqlite") as db:
            history = db.list_backups()
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0].manifest_sha256, res.manifest_sha256)

    def test_restore_latest_verifies_swaps_and_runs_catch_up_hook(self) -> None:
        _seed_store(self.src_dir, load_kw=55.0)
        bkp = self._service(self.src_dir).backup(_BUCKET)
        called: list[str] = []
        restored = self._service(self.dst_dir).restore(_BUCKET, catch_up=lambda: called.append("ran"))
        self.assertEqual(restored.snapshot_id, bkp.snapshot_id)
        self.assertEqual(restored.files_restored, 2)
        self.assertEqual(restored.observation_rows, 2)
        self.assertEqual(restored.entity_count, 1)
        self.assertTrue(restored.caught_up)
        self.assertEqual(called, ["ran"])
        with DuckDbParquetStore(self.dst_dir).open_query_connection() as con:
            loads = [r[0] for r in con.execute("SELECT load_kw FROM v_observations ORDER BY timestamp_utc").fetchall()]
        self.assertEqual(loads, [55.0, 56.0])

    def test_restore_falls_back_to_ls_and_prunes_extra_remote_parquet(self) -> None:
        _seed_store(self.src_dir)
        bkp = self._service(self.src_dir).backup(_BUCKET)
        del self.obj.objects[f"{_BUCKET}/latest.json"]
        extra_key = f"{_BUCKET}/parquet/observations/source=nz_emi/year=2027/month=01/part.parquet"
        self.obj.objects[extra_key] = b"not-in-manifest"
        restored = self._service(self.dst_dir).restore(_BUCKET, snapshot_id="latest")
        self.assertEqual(restored.snapshot_id, bkp.snapshot_id)
        self.assertFalse((self.dst_dir / "parquet/observations/source=nz_emi/year=2027/month=01/part.parquet").exists())

    def test_restore_rejects_corrupted_parquet_without_touching_live_dir(self) -> None:
        _seed_store(self.src_dir, load_kw=10.0)
        self._service(self.src_dir).backup(_BUCKET)
        _seed_store(self.dst_dir, load_kw=99.0)
        pq_key = f"{_BUCKET}/parquet/observations/source=nz_emi/year=2026/month=11/part.parquet"
        self.obj.objects[pq_key] = self.obj.objects[pq_key] + b"corrupt"
        with self.assertRaises(BackupVerificationError):
            self._service(self.dst_dir).restore(_BUCKET)
        with DuckDbParquetStore(self.dst_dir).open_query_connection() as con:
            loads = [r[0] for r in con.execute("SELECT load_kw FROM v_observations ORDER BY timestamp_utc").fetchall()]
        self.assertEqual(loads, [99.0, 100.0])
        self.assertEqual([p.name for p in self.dst_dir.glob(".restore-*")], [])

    def test_restore_rejects_corrupted_sqlite_and_path_traversal_manifest(self) -> None:
        _seed_store(self.src_dir)
        bkp = self._service(self.src_dir).backup(_BUCKET)
        db_key = f"{_BUCKET}/snapshots/{bkp.snapshot_id}/state.sqlite"
        saved_db = self.obj.objects[db_key]
        self.obj.objects[db_key] = b"tampered-bytes"
        with self.assertRaises(BackupVerificationError):
            self._service(self.dst_dir).restore(_BUCKET, snapshot_id=bkp.snapshot_id)
        self.obj.objects[db_key] = saved_db
        bad_manifest = json.dumps({
            "schema_version": 1, "snapshot_id": bkp.snapshot_id, "created_utc": bkp.created_utc,
            "files": [{"rel_path": "../escape.txt", "size_bytes": 1, "sha256": "0" * 64}],
        }).encode("utf-8")
        self.obj.objects[f"{_BUCKET}/snapshots/{bkp.snapshot_id}/manifest.json"] = bad_manifest
        with self.assertRaises(BackupVerificationError):
            self._service(self.dst_dir).restore(_BUCKET, snapshot_id=bkp.snapshot_id)

    def test_restore_empty_bucket_raises_verification_error(self) -> None:
        with self.assertRaises(BackupVerificationError):
            self._service(self.dst_dir).restore(_BUCKET)

    def test_verify_detects_missing_or_corrupt_files(self) -> None:
        svc = self._service(self.src_dir)
        with self.assertRaises(BackupVerificationError):
            svc.verify()
        _seed_store(self.src_dir)
        with self.assertRaises(ValueError):
            svc.backup(_BUCKET, buffer_hours=-1)
        svc.backup(_BUCKET, compact=False)
        svc.backup(_BUCKET, compact=True)
        ok = svc.verify()
        self.assertTrue(ok.sqlite_ok)
        self.assertEqual(ok.parquet_files, 1)
        self.assertEqual(ok.observation_rows, 2)
        pq = self.src_dir / "parquet/observations/source=nz_emi/year=2026/month=11/part.parquet"
        pq.write_bytes(b"not-a-parquet-file")
        with self.assertRaises(BackupVerificationError):
            svc.verify()
        (self.src_dir / "state.sqlite").write_bytes(b"corrupt-sqlite")
        with self.assertRaises(BackupVerificationError):
            svc.verify()

    def test_verify_blocks_pre_v2_schema_restore(self) -> None:
        v1_dir = self.root / "v1_data"
        v1_dir.mkdir()
        with sqlite3.connect(v1_dir / "state.sqlite") as con:
            con.executescript(
                "CREATE TABLE live_observations (timestamp_utc INTEGER);"
                "CREATE TABLE entities (entity_id TEXT);"
                "CREATE TABLE checkpoints (cursor_key TEXT);"
                "CREATE TABLE backup_history (snapshot_id TEXT);"
            )
        with self.assertRaises(BackupVerificationError):
            self._service(v1_dir).verify()

    def test_verify_respects_tight_duckdb_limits_with_compacted_parquet(self) -> None:
        _seed_store(self.src_dir)
        tight_store = DuckDbParquetStore(self.src_dir, memory_limit_mb=64, threads=1)
        tight_store.compact_from_sqlite(prune_sqlite=True)
        res = BackupService(tight_store, self.obj, self.clock).verify()
        self.assertTrue(res.sqlite_ok)
        self.assertEqual(res.parquet_files, 2)
        self.assertEqual(res.observation_rows, 2)
        self.assertEqual(res.entity_count, 1)

    def test_backup_verify_and_restore_includes_optional_forecasting_sqlite(self) -> None:
        _seed_store(self.src_dir, load_kw=55.0)
        _seed_forecasting_db(self.src_dir, marker="model-v2")
        bkp = self._service(self.src_dir).backup(_BUCKET)
        self.assertEqual(bkp.file_count, 3)
        manifest_key = f"{_BUCKET}/snapshots/{bkp.snapshot_id}/manifest.json"
        manifest = BackupManifest.from_json_bytes(self.obj.objects[manifest_key])
        self.assertTrue(manifest.has_forecasting_db)
        self.assertIn(f"{_BUCKET}/snapshots/{bkp.snapshot_id}/forecasting.sqlite", self.obj.objects)

        _seed_store(self.dst_dir, load_kw=12.0)
        _seed_forecasting_db(self.dst_dir, marker="stale-v1")
        (self.dst_dir / "forecasting.sqlite-wal").write_bytes(b"stale-wal")

        restored = self._service(self.dst_dir).restore(_BUCKET)
        self.assertEqual(restored.files_restored, 3)
        self.assertEqual(_read_forecasting_marker(self.dst_dir), "model-v2")
        self.assertFalse((self.dst_dir / "forecasting.sqlite-wal").exists())

    def test_forecasting_sqlite_tamper_and_corruption_rejected_and_legacy_restore_compatible(self) -> None:
        _seed_store(self.src_dir)
        _seed_forecasting_db(self.src_dir, marker="good-v1")
        bkp = self._service(self.src_dir).backup(_BUCKET)

        _seed_store(self.dst_dir, load_kw=88.0)
        _seed_forecasting_db(self.dst_dir, marker="live-safe")
        fdb_key = f"{_BUCKET}/snapshots/{bkp.snapshot_id}/forecasting.sqlite"
        saved = self.obj.objects[fdb_key]
        self.obj.objects[fdb_key] = b"tampered-forecasting-db"
        with self.assertRaises(BackupVerificationError):
            self._service(self.dst_dir).restore(_BUCKET, snapshot_id=bkp.snapshot_id)
        self.assertEqual(_read_forecasting_marker(self.dst_dir), "live-safe")
        self.obj.objects[fdb_key] = saved

        (self.src_dir / "forecasting.sqlite").write_bytes(b"not-a-sqlite-db")
        with self.assertRaises(BackupVerificationError):
            self._service(self.src_dir).verify()

        (self.src_dir / "forecasting.sqlite").unlink()
        legacy_obj = FakeObjectStore()
        BackupService(DuckDbParquetStore(self.src_dir), legacy_obj, self.clock).backup(_BUCKET)
        res = BackupService(DuckDbParquetStore(self.dst_dir), legacy_obj, self.clock).restore(_BUCKET)
        self.assertEqual(res.files_restored, 2)
        self.assertFalse((self.dst_dir / "forecasting.sqlite").exists())

    def test_swap_rollback_preserves_state_and_forecasting_db_on_failure(self) -> None:
        from forecast_data.backup import _swap_into_live_dir

        _seed_store(self.dst_dir, load_kw=33.0)
        _seed_forecasting_db(self.dst_dir, marker="before-fail")
        broken_stage = self.root / "broken_stage"
        broken_stage.mkdir()
        (broken_stage / "state.sqlite").write_bytes((self.dst_dir / "state.sqlite").read_bytes())
        with self.assertRaises(FileNotFoundError):
            _swap_into_live_dir(broken_stage, self.dst_dir, has_parquet=False, has_forecasting_db=True)
        self.assertTrue((self.dst_dir / "state.sqlite").is_file())
        self.assertEqual(_read_forecasting_marker(self.dst_dir), "before-fail")

    def test_backup_rejects_corrupt_sqlite_before_uploading_or_updating_latest(self) -> None:
        _seed_store(self.src_dir, load_kw=40.0)
        good = self._service(self.src_dir).backup(_BUCKET, compact=False)
        latest_before = self.obj.objects[f"{_BUCKET}/latest.json"]
        keys_before = set(self.obj.objects)

        self.clock.advance(seconds=3600)
        (self.src_dir / "forecasting.sqlite").write_bytes(b"corrupt-forecasting-db")
        with self.assertRaises(BackupVerificationError):
            self._service(self.src_dir).backup(_BUCKET, compact=False)
        self.assertEqual(set(self.obj.objects), keys_before)
        self.assertEqual(self.obj.objects[f"{_BUCKET}/latest.json"], latest_before)

        (self.src_dir / "forecasting.sqlite").unlink()
        (self.src_dir / "state.sqlite").write_bytes(b"corrupt-state-db")
        with self.assertRaises(BackupVerificationError):
            self._service(self.src_dir).backup(_BUCKET, compact=False)
        self.assertEqual(set(self.obj.objects), keys_before)
        self.assertEqual(json.loads(self.obj.objects[f"{_BUCKET}/latest.json"])["snapshot_id"], good.snapshot_id)

    def test_backup_holds_pipeline_lock_during_upload(self) -> None:
        import fcntl
        import os
        from forecast_data.models import PIPELINE_LOCK_FILENAME

        _seed_store(self.src_dir, load_kw=45.0)
        lock_path = self.src_dir / PIPELINE_LOCK_FILENAME
        locked_during_upload: list[bool] = []

        class _LockProbeStore(FakeObjectStore):
            def cp(self, src: pathlib.Path | str, dst: pathlib.Path | str) -> None:
                fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o640)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked_during_upload.append(False)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except BlockingIOError:
                        locked_during_upload.append(True)
                finally:
                    os.close(fd)
                super().cp(src, dst)

        svc = BackupService(DuckDbParquetStore(self.src_dir), _LockProbeStore(), self.clock)
        svc.backup(_BUCKET, compact=False)
        self.assertTrue(locked_during_upload)
        self.assertTrue(all(locked_during_upload))


if __name__ == "__main__":
    unittest.main()
