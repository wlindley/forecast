"""Checksumming GCS backup, verified atomic restore, and integrity checks.

User docs:
    Construct `BackupService(store, object_store, clock)` to:
    - `backup(bucket_uri, compact=True, buffer_hours=48)`: compacts finalized
      SQLite rows, snapshots `state.sqlite` (and optional `forecasting.sqlite`
      when present) via `sqlite3.Connection.backup`, writes a SHA-256
      `manifest.json` + `latest.json`, syncs Parquet via `ObjectStore.rsync`,
      and records the run in `backup_history`.
    - `verify(data_dir=None)`: verifies SQLite integrity (`state.sqlite` and
      optional `forecasting.sqlite`) and DuckDB/Parquet readability.
    - `restore(bucket_uri, snapshot_id="latest", catch_up=None)`: downloads
      into a staging directory, verifies every SHA-256 and DB/Parquet
      integrity before swapping the live data directory, and invokes the
      optional `catch_up` hook.

Maintainer docs:
    Depends only on `forecast_common/{clock,files,validation}`,
    `boundaries/object_store`, `models`, `state`,
    `storage/duckdb_store`, `duckdb`, and Python stdlib (never imports
    `ingest` or `cli`, preserving the strict one-way DAG). Staging happens
    inside `data_dir` so swaps stay atomic on the same filesystem even when
    the parent directory (e.g. `/var/lib`) is root-owned.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import duckdb

from forecast_common.clock import Clock
from forecast_common.files import sha256_file as _common_sha256_file
from forecast_common.validation import require_non_neg_int, validate_path_id, validate_sha256_hex
from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.models import SCHEMA_VERSION, SchemaVersionError, align_5m_floor, to_epoch_utc
from forecast_data.state import BackupRecord, StateDb
from forecast_data.storage.duckdb_store import CompactionSummary, DuckDbParquetStore
from forecast_data.storage.query_helpers import sql_quote

_BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_FORECASTING_DB_NAME = "forecasting.sqlite"
_SQLITE_MANIFEST_PATHS = frozenset({"state.sqlite", _FORECASTING_DB_NAME})
_REQUIRED_TABLES = frozenset({
    "schema_meta", "live_observations", "live_covariates", "entities",
    "entity_hierarchy", "checkpoints", "reconciliation_audit", "backup_history",
})


class BackupVerificationError(ValueError):
    """Raised when a backup manifest, checksum, or database integrity check fails."""


def validate_bucket_uri(bucket_uri: str) -> str:
    """Validate and normalize a `gs://<bucket>[/prefix]` URI."""
    if not bucket_uri.startswith("gs://") or any(ch.isspace() for ch in bucket_uri):
        raise ValueError(f"bucket_uri must be a valid gs:// URI without whitespace, got {bucket_uri!r}")
    rest = bucket_uri[5:].rstrip("/")
    parts = rest.split("/") if rest else []
    if not parts or not _BUCKET_NAME_RE.match(parts[0]):
        raise ValueError(f"Invalid GCS bucket name in {bucket_uri!r}")
    if any(seg in ("", ".", "..") for seg in parts[1:]):
        raise ValueError(f"Invalid GCS prefix segments in {bucket_uri!r}")
    return f"gs://{'/'.join(parts)}"


def validate_snapshot_id(snapshot_id: str) -> str:
    """Validate `latest` or a safe snapshot identifier without path separators."""
    if snapshot_id == "latest":
        return snapshot_id
    return validate_path_id(snapshot_id, "snapshot_id", max_len=64)


def _validate_manifest_rel_path(rel_path: str) -> str:
    if rel_path in _SQLITE_MANIFEST_PATHS:
        return rel_path
    parts = rel_path.split("/")
    valid_pq = (
        rel_path.startswith("parquet/")
        and rel_path.endswith(".parquet")
        and "\\" not in rel_path
        and all(seg not in ("", ".", "..") for seg in parts)
    )
    if not valid_pq:
        raise BackupVerificationError(f"Unsafe or unsupported manifest path: {rel_path!r}")
    return rel_path


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    """Return `(sha256_hex, size_bytes)` by streaming `path` in 64 KiB chunks."""
    return _common_sha256_file(path), path.stat().st_size


@dataclass(frozen=True)
class ManifestEntry:
    rel_path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_manifest_rel_path(self.rel_path)
        if self.size_bytes < 0:
            raise BackupVerificationError(f"Negative size_bytes for {self.rel_path!r}")
        try:
            validate_sha256_hex(self.sha256, f"sha256 for {self.rel_path!r}")
        except ValueError as exc:
            raise BackupVerificationError(str(exc)) from exc


@dataclass(frozen=True)
class BackupManifest:
    schema_version: int
    snapshot_id: str
    created_utc: int
    files: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise BackupVerificationError(f"Unsupported manifest schema_version: {self.schema_version!r}")
        try:
            validate_snapshot_id(self.snapshot_id)
        except ValueError as exc:
            raise BackupVerificationError(str(exc)) from exc
        if len({e.rel_path for e in self.files}) != len(self.files):
            raise BackupVerificationError("Duplicate rel_path entries in manifest")

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def total_bytes(self) -> int:
        return sum(e.size_bytes for e in self.files)

    @property
    def parquet_paths(self) -> frozenset[str]:
        return frozenset(e.rel_path for e in self.files if e.rel_path.startswith("parquet/"))

    @property
    def has_forecasting_db(self) -> bool:
        return any(e.rel_path == _FORECASTING_DB_NAME for e in self.files)

    def to_json_bytes(self) -> bytes:
        payload = {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "created_utc": self.created_utc,
            "files": [
                {"rel_path": e.rel_path, "size_bytes": e.size_bytes, "sha256": e.sha256}
                for e in sorted(self.files, key=lambda item: item.rel_path)
            ],
        }
        return (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> BackupManifest:
        try:
            data = json.loads(raw.decode("utf-8"))
            entries = tuple(
                ManifestEntry(str(item["rel_path"]), int(item["size_bytes"]), str(item["sha256"]))
                for item in data["files"]
            )
            return cls(int(data["schema_version"]), str(data["snapshot_id"]), int(data["created_utc"]), entries)
        except BackupVerificationError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise BackupVerificationError(f"Malformed backup manifest: {exc}") from exc


@dataclass(frozen=True)
class BackupResult:
    snapshot_id: str
    created_utc: int
    bucket_uri: str
    file_count: int
    total_bytes: int
    manifest_sha256: str
    compacted_observations: int
    compacted_covariates: int


@dataclass(frozen=True)
class VerifyResult:
    sqlite_ok: bool
    parquet_files: int
    observation_rows: int
    entity_count: int


@dataclass(frozen=True)
class RestoreResult:
    snapshot_id: str
    bucket_uri: str
    files_restored: int
    total_bytes: int
    manifest_sha256: str
    observation_rows: int
    entity_count: int
    caught_up: bool


def _sqlite_online_backup(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(src_path, timeout=30.0)) as src_con:
        with contextlib.closing(sqlite3.connect(dst_path)) as dst_con:
            src_con.backup(dst_con)


def _verify_sqlite(db_path: pathlib.Path) -> None:
    if not db_path.is_file():
        raise BackupVerificationError(f"Missing state.sqlite at {db_path}")
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
            integrity = con.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise BackupVerificationError(f"SQLite integrity_check failed: {integrity!r}")
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            missing = _REQUIRED_TABLES - tables
            if missing:
                raise BackupVerificationError(f"SQLite missing required tables: {sorted(missing)}")
            ver_row = con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    except sqlite3.DatabaseError as exc:
        raise BackupVerificationError(f"Unreadable SQLite database: {exc}") from exc
    found = None if ver_row is None else str(ver_row[0])
    if found != str(SCHEMA_VERSION):
        raise BackupVerificationError(
            f"Unsupported state.sqlite schema_version: found {found!r}, expected {str(SCHEMA_VERSION)!r}"
        )


def _verify_optional_sqlite(db_path: pathlib.Path) -> None:
    if not db_path.is_file():
        return
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
            integrity = con.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise BackupVerificationError(f"SQLite integrity_check failed for {db_path.name}: {integrity!r}")
    except sqlite3.DatabaseError as exc:
        raise BackupVerificationError(f"Unreadable SQLite database {db_path.name}: {exc}") from exc


def _verify_parquet_dir(parquet_dir: pathlib.Path) -> int:
    files = sorted(parquet_dir.rglob("*.parquet")) if parquet_dir.is_dir() else []
    try:
        with duckdb.connect(":memory:") as con:
            for path in files:
                quoted = sql_quote(path)
                con.execute(f"SELECT COUNT(*) FROM read_parquet('{quoted}')").fetchone()
    except duckdb.Error as exc:
        raise BackupVerificationError(f"Unreadable Parquet file: {exc}") from exc
    return len(files)


def _build_manifest_entries(
    data_dir: pathlib.Path,
    staged_db: pathlib.Path,
    staged_forecasting_db: pathlib.Path | None = None,
) -> tuple[ManifestEntry, ...]:
    db_sha, db_size = sha256_file(staged_db)
    entries = [ManifestEntry("state.sqlite", db_size, db_sha)]
    if staged_forecasting_db is not None:
        fdb_sha, fdb_size = sha256_file(staged_forecasting_db)
        entries.append(ManifestEntry(_FORECASTING_DB_NAME, fdb_size, fdb_sha))
    parquet_dir = data_dir / "parquet"
    if parquet_dir.is_dir():
        for path in sorted(parquet_dir.rglob("*.parquet")):
            rel = path.relative_to(data_dir).as_posix()
            sha, size = sha256_file(path)
            entries.append(ManifestEntry(rel, size, sha))
    return tuple(entries)


def _verify_staged_checksums(stage_dir: pathlib.Path, manifest: BackupManifest) -> None:
    if not any(e.rel_path == "state.sqlite" for e in manifest.files):
        raise BackupVerificationError("Manifest is missing required state.sqlite entry")
    for entry in manifest.files:
        target = stage_dir / entry.rel_path
        if not target.is_file():
            raise BackupVerificationError(f"Missing restored file: {entry.rel_path}")
        actual_sha, actual_size = sha256_file(target)
        if actual_size != entry.size_bytes or actual_sha != entry.sha256:
            raise BackupVerificationError(
                f"Checksum mismatch for {entry.rel_path}: expected {entry.sha256} ({entry.size_bytes}B), "
                f"got {actual_sha} ({actual_size}B)"
            )


def _prune_unlisted_parquet(stage_dir: pathlib.Path, expected_paths: frozenset[str]) -> None:
    parquet_dir = stage_dir / "parquet"
    if not parquet_dir.is_dir():
        return
    for path in sorted(parquet_dir.rglob("*"), reverse=True):
        if path.is_file() and path.relative_to(stage_dir).as_posix() not in expected_paths:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _rollback_swap(live_dir: pathlib.Path, old_dir: pathlib.Path) -> None:
    old_pq, live_pq = old_dir / "parquet", live_dir / "parquet"
    if old_pq.exists():
        if live_pq.exists():
            shutil.rmtree(live_pq, ignore_errors=True)
        os.replace(old_pq, live_pq)
    for db_name in ("state.sqlite", _FORECASTING_DB_NAME):
        for suffix in ("", "-wal", "-shm"):
            old_path = old_dir / f"{db_name}{suffix}"
            if old_path.exists():
                os.replace(old_path, live_dir / f"{db_name}{suffix}")


def _swap_sqlite_file(
    stage_dir: pathlib.Path, live_dir: pathlib.Path, old_dir: pathlib.Path, filename: str, *, include_staged: bool
) -> None:
    # Stash the existing DB and its WAL/SHM sidecars in `old_dir` so rollback preserves live
    # uncommitted frames while a successful swap discards stale sidecars cleanly.
    for suffix in ("", "-wal", "-shm"):
        live_path = live_dir / f"{filename}{suffix}"
        if live_path.exists():
            os.replace(live_path, old_dir / f"{filename}{suffix}")
    if include_staged:
        os.replace(stage_dir / filename, live_dir / filename)


def _swap_into_live_dir(
    stage_dir: pathlib.Path, live_dir: pathlib.Path, *, has_parquet: bool, has_forecasting_db: bool = False
) -> None:
    # Coordinate `parquet/`, `state.sqlite`, and optional `forecasting.sqlite` under one rollback dir.
    old_dir = live_dir / f".restore-old-{uuid.uuid4().hex}"
    old_dir.mkdir(parents=True, exist_ok=True)
    try:
        live_pq = live_dir / "parquet"
        if live_pq.exists():
            os.replace(live_pq, old_dir / "parquet")
        if has_parquet:
            os.replace(stage_dir / "parquet", live_pq)
        _swap_sqlite_file(stage_dir, live_dir, old_dir, "state.sqlite", include_staged=True)
        _swap_sqlite_file(stage_dir, live_dir, old_dir, _FORECASTING_DB_NAME, include_staged=has_forecasting_db)
    except Exception:
        _rollback_swap(live_dir, old_dir)
        raise
    else:
        shutil.rmtree(old_dir, ignore_errors=True)


class BackupService:
    """Orchestrates incremental GCS backups, SHA-256 verification, and atomic restore."""

    def __init__(self, store: DuckDbParquetStore, object_store: ObjectStore, clock: Clock) -> None:
        self._store = store
        self._object_store = object_store
        self._clock = clock

    def _compact_if_requested(self, compact: bool, buffer_hours: int) -> CompactionSummary:
        if not compact or not self._store.state_db_path.is_file():
            return CompactionSummary(0, 0, 0)
        cutoff = None if buffer_hours <= 0 else align_5m_floor(self._clock.now_utc()) - buffer_hours * 3600
        return self._store.compact_from_sqlite(cutoff_utc=cutoff, prune_sqlite=True)

    def _upload_snapshot(
        self,
        base_uri: str,
        snapshot_id: str,
        stage_dir: pathlib.Path,
        has_parquet: bool,
        has_forecasting_db: bool,
    ) -> None:
        if has_parquet:
            self._object_store.rsync(self._store.data_dir / "parquet", f"{base_uri}/parquet", delete_unmatched=False)
        snap_uri = f"{base_uri}/snapshots/{snapshot_id}"
        self._object_store.cp(stage_dir / "state.sqlite", f"{snap_uri}/state.sqlite")
        if has_forecasting_db:
            self._object_store.cp(stage_dir / _FORECASTING_DB_NAME, f"{snap_uri}/{_FORECASTING_DB_NAME}")
        self._object_store.cp(stage_dir / "manifest.json", f"{snap_uri}/manifest.json")
        self._object_store.cp(stage_dir / "latest.json", f"{base_uri}/latest.json")

    def _stage_snapshot(self, snapshot_id: str, created_utc: int, stage_dir: pathlib.Path) -> tuple[BackupManifest, str]:
        _sqlite_online_backup(self._store.state_db_path, stage_dir / "state.sqlite")
        fdb_src = self._store.data_dir / _FORECASTING_DB_NAME
        staged_fdb: pathlib.Path | None = None
        if fdb_src.is_file():
            staged_fdb = stage_dir / _FORECASTING_DB_NAME
            _sqlite_online_backup(fdb_src, staged_fdb)
        entries = _build_manifest_entries(self._store.data_dir, stage_dir / "state.sqlite", staged_fdb)
        manifest = BackupManifest(1, snapshot_id, created_utc, entries)
        manifest_bytes = manifest.to_json_bytes()
        (stage_dir / "manifest.json").write_bytes(manifest_bytes)
        (stage_dir / "latest.json").write_bytes(
            (json.dumps({"snapshot_id": snapshot_id}, sort_keys=True) + "\n").encode("utf-8")
        )
        return manifest, hashlib.sha256(manifest_bytes).hexdigest()

    def backup(self, bucket_uri: str, *, compact: bool = True, buffer_hours: int = 48) -> BackupResult:
        """Compact, snapshot SQLite, write SHA-256 manifest, and upload to GCS."""
        base_uri = validate_bucket_uri(bucket_uri)
        require_non_neg_int(buffer_hours, "buffer_hours")
        now = self._clock.now_utc()
        snapshot_id, created_utc = now.strftime("%Y%m%dT%H%M%SZ"), to_epoch_utc(now)
        comp = self._compact_if_requested(compact, buffer_hours)
        with StateDb(self._store.state_db_path):
            pass
        stage_dir = self._store.data_dir / f".backup-stage-{uuid.uuid4().hex}"
        try:
            manifest, manifest_sha = self._stage_snapshot(snapshot_id, created_utc, stage_dir)
            self._upload_snapshot(
                base_uri, snapshot_id, stage_dir, bool(manifest.parquet_paths), manifest.has_forecasting_db
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        with StateDb(self._store.state_db_path) as db:
            db.record_backup(BackupRecord(snapshot_id, created_utc, base_uri, manifest.file_count, manifest.total_bytes, manifest_sha))
        return BackupResult(
            snapshot_id, created_utc, base_uri, manifest.file_count, manifest.total_bytes,
            manifest_sha, comp.observations_compacted, comp.covariates_compacted,
        )

    def verify(self, data_dir: pathlib.Path | None = None) -> VerifyResult:
        """Verify SQLite integrity, Parquet readability, and unified DuckDB views."""
        target = self._store.data_dir if data_dir is None else pathlib.Path(data_dir)
        _verify_sqlite(target / "state.sqlite")
        _verify_optional_sqlite(target / _FORECASTING_DB_NAME)
        pq_count = _verify_parquet_dir(target / "parquet")
        store = (
            self._store
            if data_dir is None
            else DuckDbParquetStore(target, memory_limit_mb=self._store.memory_limit_mb, threads=self._store.threads)
        )
        try:
            with store.open_query_connection() as con:
                # Reference NOT NULL columns: DuckDB's sqlite_scanner maps bare COUNT(*) to ROWID,
                # which fails on SQLite WITHOUT ROWID tables (`entities`, `live_observations`).
                obs_row = con.execute("SELECT COUNT(timestamp_utc) FROM v_observations").fetchone()
                con.execute("SELECT COUNT(timestamp_utc) FROM v_covariates").fetchone()
                ent_row = con.execute("SELECT COUNT(entity_id) FROM v_entities").fetchone()
                obs_rows = 0 if obs_row is None else int(obs_row[0])
                entity_count = 0 if ent_row is None else int(ent_row[0])
        except (duckdb.Error, SchemaVersionError) as exc:
            raise BackupVerificationError(f"Unified DuckDB view query failed: {exc}") from exc
        return VerifyResult(True, pq_count, obs_rows, entity_count)

    def _resolve_snapshot_id(self, base_uri: str, snapshot_id: str, stage_dir: pathlib.Path) -> str:
        if snapshot_id != "latest":
            return validate_snapshot_id(snapshot_id)
        latest_path = stage_dir / "latest.json"
        try:
            self._object_store.cp(f"{base_uri}/latest.json", latest_path)
            data = json.loads(latest_path.read_text(encoding="utf-8"))
            return validate_snapshot_id(str(data["snapshot_id"]))
        except (subprocess.CalledProcessError, json.JSONDecodeError, KeyError, ValueError):
            entries = self._object_store.ls(f"{base_uri}/snapshots/")
            names = sorted(e.rstrip("/").rsplit("/", 1)[-1] for e in entries if e.rstrip("/"))
            if not names:
                raise BackupVerificationError(f"No snapshots found in {base_uri}")
            return validate_snapshot_id(names[-1])

    def _download_and_verify_stage(self, base_uri: str, snapshot_id: str, stage_dir: pathlib.Path) -> tuple[BackupManifest, str]:
        snap_uri = f"{base_uri}/snapshots/{snapshot_id}"
        manifest_path = stage_dir / "manifest.json"
        try:
            self._object_store.cp(f"{snap_uri}/manifest.json", manifest_path)
            manifest_bytes = manifest_path.read_bytes()
            manifest = BackupManifest.from_json_bytes(manifest_bytes)
            self._object_store.cp(f"{snap_uri}/state.sqlite", stage_dir / "state.sqlite")
            if manifest.has_forecasting_db:
                self._object_store.cp(f"{snap_uri}/{_FORECASTING_DB_NAME}", stage_dir / _FORECASTING_DB_NAME)
            if manifest.parquet_paths:
                self._object_store.rsync(f"{base_uri}/parquet", stage_dir / "parquet", delete_unmatched=True)
                _prune_unlisted_parquet(stage_dir, manifest.parquet_paths)
        except subprocess.CalledProcessError as exc:
            raise BackupVerificationError(f"Failed downloading snapshot {snapshot_id!r}: {exc.stderr or exc}") from exc
        _verify_staged_checksums(stage_dir, manifest)
        self.verify(stage_dir)
        return manifest, hashlib.sha256(manifest_bytes).hexdigest()

    def restore(
        self,
        bucket_uri: str,
        *,
        snapshot_id: str = "latest",
        catch_up: Callable[[], object] | None = None,
    ) -> RestoreResult:
        """Download, verify SHA-256 + DB integrity in staging, swap atomically, and optionally catch up."""
        base_uri = validate_bucket_uri(bucket_uri)
        validate_snapshot_id(snapshot_id)
        self._store.data_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = self._store.data_dir / f".restore-stage-{uuid.uuid4().hex}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            resolved = self._resolve_snapshot_id(base_uri, snapshot_id, stage_dir)
            manifest, manifest_sha = self._download_and_verify_stage(base_uri, resolved, stage_dir)
            _swap_into_live_dir(
                stage_dir,
                self._store.data_dir,
                has_parquet=bool(manifest.parquet_paths),
                has_forecasting_db=manifest.has_forecasting_db,
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        verified = self.verify(self._store.data_dir)
        if catch_up is not None:
            catch_up()
        return RestoreResult(
            resolved, base_uri, manifest.file_count, manifest.total_bytes, manifest_sha,
            verified.observation_rows, verified.entity_count, caught_up=catch_up is not None,
        )
