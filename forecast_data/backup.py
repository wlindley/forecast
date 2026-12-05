"""Checksumming GCS backup, verified atomic restore, and integrity checks.

User docs:
    Construct `BackupService(store, object_store, clock)` to:
    - `backup(bucket_uri, compact=True, buffer_hours=48)`: compacts finalized
      SQLite rows, snapshots `state.sqlite` via `sqlite3.Connection.backup`,
      writes a SHA-256 `manifest.json` + `latest.json`, syncs Parquet via
      `ObjectStore.rsync`, and records the run in `backup_history`.
    - `verify(data_dir=None)`: verifies SQLite integrity and DuckDB/Parquet
      readability.
    - `restore(bucket_uri, snapshot_id="latest", catch_up=None)`: downloads
      into a staging directory, verifies every SHA-256 and DB/Parquet
      integrity before swapping the live data directory, and invokes the
      optional `catch_up` hook.

Maintainer docs:
    Depends only on `boundaries/{clock,object_store}`, `models`, `state`,
    `storage/duckdb_store`, `duckdb`, and Python stdlib (never imports
    `ingest` or `cli`, preserving the strict one-way DAG). Staging happens
    inside `data_dir` so swaps stay atomic on the same filesystem even when
    the parent directory (e.g. `/var/lib`) is root-owned.
"""
from __future__ import annotations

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

from forecast_data.boundaries.clock import Clock
from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.models import align_5m_floor, to_epoch_utc
from forecast_data.state import BackupRecord, StateDb
from forecast_data.storage.duckdb_store import CompactionSummary, DuckDbParquetStore

_BUCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_TABLES = frozenset({"live_observations", "entities", "checkpoints", "backup_history"})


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
    if not _SNAPSHOT_ID_RE.match(snapshot_id) or ".." in snapshot_id:
        raise ValueError(f"Invalid snapshot_id: {snapshot_id!r}")
    return snapshot_id


def _validate_manifest_rel_path(rel_path: str) -> str:
    if rel_path == "state.sqlite":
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
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


@dataclass(frozen=True)
class ManifestEntry:
    rel_path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _validate_manifest_rel_path(self.rel_path)
        if self.size_bytes < 0:
            raise BackupVerificationError(f"Negative size_bytes for {self.rel_path!r}")
        if not _SHA256_RE.match(self.sha256):
            raise BackupVerificationError(f"Invalid sha256 for {self.rel_path!r}")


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


