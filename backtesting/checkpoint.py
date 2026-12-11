"""Resumable SQLite WAL checkpoint store and single-flight run lock for backtests.

User docs:
    Represent completed fold or trial work units with `WorkUnitKey` and
    `CompletedWorkUnit`, persist resumable run progress via `CheckpointStore`
    (`SqliteCheckpointStore` for durable WAL-backed runs or
    `InMemoryCheckpointStore` for fast unit tests), and guard single-flight
    execution on `agents-vm` with `RunLock`.

Maintainer docs:
    Leaf module in `backtesting` depending only on stdlib (`abc`, `errno`,
    `fcntl`, `json`, `os`, `pathlib`, `sqlite3`), `forecast_common.validation`,
    and `forecasting` (zero deep imports). `SqliteCheckpointStore` enforces
    schema v1 via `schema_meta`, `WITHOUT ROWID` tables, WAL journaling,
    `busy_timeout=30000`, and atomic transactions.
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
    validate_path_id,
    validate_sha256_hex,
)
from forecasting import require_aligned_span

CHECKPOINT_SCHEMA_VERSION = 1
_SQLITE_BUSY_TIMEOUT_MS = 30000

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT NOT NULL PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT NOT NULL PRIMARY KEY,
    spec_sha256 TEXT NOT NULL,
    created_utc INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS completed_work_units (
    run_id TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    series_id TEXT NOT NULL,
    horizon_seconds INTEGER NOT NULL,
    target_quantile REAL NOT NULL,
    unit_index INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    completed_at_utc INTEGER NOT NULL,
    PRIMARY KEY (run_id, model_alias, series_id, horizon_seconds, target_quantile, unit_index),
    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
) WITHOUT ROWID;
"""

_UPSERT_UNIT_SQL = """
INSERT INTO completed_work_units (
    run_id, model_alias, series_id, horizon_seconds, target_quantile,
    unit_index, payload_json, completed_at_utc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (run_id, model_alias, series_id, horizon_seconds, target_quantile, unit_index)
DO UPDATE SET
    payload_json = excluded.payload_json,
    completed_at_utc = excluded.completed_at_utc
"""


class CheckpointMismatchError(ValueError):
    """Raised when attempting to resume a `run_id` with a different `spec_sha256`."""


class BacktestLockError(RuntimeError):
    """Raised when another backtest process holds the exclusive run lock."""


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _parse_finite_json_object(payload_json: object) -> dict[str, Any]:
    if not isinstance(payload_json, str):
        raise ValueError(f"payload_json must be str, got {type(payload_json).__name__}")
    try:
        parsed = json.loads(payload_json, parse_constant=_reject_non_finite_json)
    except ValueError as exc:
        raise ValueError(f"payload_json must be a valid finite JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"payload_json must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def _validate_run_id(run_id: object) -> str:
    return validate_path_id(run_id, "run_id", max_len=128)


@dataclass(frozen=True)
class WorkUnitKey:
    """Unique deterministic key identifying one fold or Monte Carlo trial work unit."""

    model_alias: str
    series_id: str
    horizon_seconds: int
    target_quantile: float
    unit_index: int

    def __post_init__(self) -> None:
        validate_path_id(self.model_alias, "model_alias")
        require_non_empty_str(self.series_id, "series_id", trimmed=True)
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        q = require_finite_float(self.target_quantile, "target_quantile")
        if not (0.0 < q < 1.0):
            raise ValueError(f"target_quantile must be strictly in (0, 1), got {q!r}")
        object.__setattr__(self, "target_quantile", q)
        require_non_neg_int(self.unit_index, "unit_index")

    @property
    def sort_key(self) -> tuple[str, str, int, float, int]:
        return (self.model_alias, self.series_id, self.horizon_seconds, self.target_quantile, self.unit_index)


@dataclass(frozen=True)
class CompletedWorkUnit:
    """Immutable completed work-unit checkpoint payload with UTC completion timestamp."""

    key: WorkUnitKey
    payload_json: str
    completed_at_utc: int

    def __post_init__(self) -> None:
        if not isinstance(self.key, WorkUnitKey):
            raise ValueError(f"key must be WorkUnitKey, got {self.key!r}")
        _parse_finite_json_object(self.payload_json)
        require_non_neg_int(self.completed_at_utc, "completed_at_utc")

    @property
    def payload(self) -> dict[str, Any]:
        return _parse_finite_json_object(self.payload_json)


class CheckpointStore(ABC):
    """Abstract persistence contract for resumable backtesting runs and completed work units."""

    @abstractmethod
    def init_run(self, run_id: str, spec_sha256: str, created_utc: int) -> None: ...

    @abstractmethod
    def verify_resume(self, run_id: str, spec_sha256: str) -> None: ...

    @abstractmethod
    def record_completed(self, run_id: str, unit: CompletedWorkUnit) -> None: ...

    @abstractmethod
    def is_completed(self, run_id: str, key: WorkUnitKey) -> bool: ...

    @abstractmethod
    def list_completed(self, run_id: str) -> dict[WorkUnitKey, CompletedWorkUnit]: ...


class InMemoryCheckpointStore(CheckpointStore):
    """Zero-disk in-memory `CheckpointStore` counterpart for fast deterministic tests."""

    def __init__(self) -> None:
        self._runs: dict[str, str] = {}
        self._units: dict[str, dict[WorkUnitKey, CompletedWorkUnit]] = {}

    def init_run(self, run_id: str, spec_sha256: str, created_utc: int) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        require_non_neg_int(created_utc, "created_utc")
        existing = self._runs.get(rid)
        if existing is not None:
            if existing != digest:
                raise CheckpointMismatchError(
                    f"Run {rid!r} already exists with spec_sha256={existing!r}, got {digest!r}"
                )
            return
        self._runs[rid] = digest
        self._units[rid] = {}

    def verify_resume(self, run_id: str, spec_sha256: str) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        if self._runs[rid] != digest:
            raise CheckpointMismatchError(
                f"Run {rid!r} spec_sha256 mismatch: stored {self._runs[rid]!r}, got {digest!r}"
            )

    def record_completed(self, run_id: str, unit: CompletedWorkUnit) -> None:
        rid = _validate_run_id(run_id)
        if not isinstance(unit, CompletedWorkUnit):
            raise TypeError(f"unit must be CompletedWorkUnit, got {type(unit).__name__}")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        self._units[rid][unit.key] = unit

    def is_completed(self, run_id: str, key: WorkUnitKey) -> bool:
        rid = _validate_run_id(run_id)
        if not isinstance(key, WorkUnitKey):
            raise TypeError(f"key must be WorkUnitKey, got {type(key).__name__}")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        return key in self._units[rid]

    def list_completed(self, run_id: str) -> dict[WorkUnitKey, CompletedWorkUnit]:
        rid = _validate_run_id(run_id)
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        units = self._units[rid]
        return {k: units[k] for k in sorted(units, key=lambda item: item.sort_key)}


def _check_or_init_schema(con: sqlite3.Connection, db_path: Path) -> None:
    tables = {
        str(row[0])
        for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    if tables:
        ver_row = (
            con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
            if "schema_meta" in tables
            else None
        )
        found = None if ver_row is None else str(ver_row[0])
        if found != str(CHECKPOINT_SCHEMA_VERSION):
            raise ValueError(
                f"Incompatible checkpoint schema at {db_path} "
                f"(found {found!r}, expected {str(CHECKPOINT_SCHEMA_VERSION)!r})"
            )
    con.executescript(_SCHEMA_SQL)
    with con:
        con.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(CHECKPOINT_SCHEMA_VERSION),),
        )


class SqliteCheckpointStore(CheckpointStore):
    """Durable SQLite WAL `CheckpointStore` with atomic per-unit transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self._path, timeout=_SQLITE_BUSY_TIMEOUT_MS / 1000.0)
        try:
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
            self._con.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
            self._con.execute("PRAGMA foreign_keys=ON")
            _check_or_init_schema(self._con, self._path)
        except Exception:
            self._con.close()
            raise

    @property
    def db_path(self) -> Path:
        return self._path

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SqliteCheckpointStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _require_run_digest(self, run_id: str) -> str:
        row = self._con.execute("SELECT spec_sha256 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        return str(row[0])

    def init_run(self, run_id: str, spec_sha256: str, created_utc: int) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        require_non_neg_int(created_utc, "created_utc")
        with self._con:
            row = self._con.execute("SELECT spec_sha256 FROM runs WHERE run_id = ?", (rid,)).fetchone()
            if row is not None:
                if str(row[0]) != digest:
                    raise CheckpointMismatchError(
                        f"Run {rid!r} already exists with spec_sha256={str(row[0])!r}, got {digest!r}"
                    )
                return
            self._con.execute(
                "INSERT INTO runs (run_id, spec_sha256, created_utc) VALUES (?, ?, ?)",
                (rid, digest, created_utc),
            )

    def verify_resume(self, run_id: str, spec_sha256: str) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        stored = self._require_run_digest(rid)
        if stored != digest:
            raise CheckpointMismatchError(f"Run {rid!r} spec_sha256 mismatch: stored {stored!r}, got {digest!r}")

    def record_completed(self, run_id: str, unit: CompletedWorkUnit) -> None:
        rid = _validate_run_id(run_id)
        if not isinstance(unit, CompletedWorkUnit):
            raise TypeError(f"unit must be CompletedWorkUnit, got {type(unit).__name__}")
        with self._con:
            self._require_run_digest(rid)
            k = unit.key
            self._con.execute(
                _UPSERT_UNIT_SQL,
                (
                    rid, k.model_alias, k.series_id, k.horizon_seconds,
                    k.target_quantile, k.unit_index, unit.payload_json, unit.completed_at_utc,
                ),
            )

    def is_completed(self, run_id: str, key: WorkUnitKey) -> bool:
        rid = _validate_run_id(run_id)
        if not isinstance(key, WorkUnitKey):
            raise TypeError(f"key must be WorkUnitKey, got {type(key).__name__}")
        self._require_run_digest(rid)
        row = self._con.execute(
            "SELECT 1 FROM completed_work_units "
            "WHERE run_id = ? AND model_alias = ? AND series_id = ? "
            "AND horizon_seconds = ? AND target_quantile = ? AND unit_index = ?",
            (rid, key.model_alias, key.series_id, key.horizon_seconds, key.target_quantile, key.unit_index),
        ).fetchone()
        return row is not None

    def list_completed(self, run_id: str) -> dict[WorkUnitKey, CompletedWorkUnit]:
        rid = _validate_run_id(run_id)
        self._require_run_digest(rid)
        rows = self._con.execute(
            "SELECT model_alias, series_id, horizon_seconds, target_quantile, unit_index, "
            "payload_json, completed_at_utc FROM completed_work_units WHERE run_id = ? "
            "ORDER BY model_alias, series_id, horizon_seconds, target_quantile, unit_index",
            (rid,),
        ).fetchall()
        result: dict[WorkUnitKey, CompletedWorkUnit] = {}
        for row in rows:
            key = WorkUnitKey(str(row[0]), str(row[1]), int(row[2]), float(row[3]), int(row[4]))
            result[key] = CompletedWorkUnit(key, str(row[5]), int(row[6]))
        return result


class RunLock:
    """Single-flight non-blocking `flock` context manager for backtest runs."""

    def __init__(self, lock_path: Path | str) -> None:
        self._lock_path = Path(lock_path)
        self._handle: TextIO | None = None

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    def acquire(self) -> RunLock:
        if self._handle is not None:
            raise BacktestLockError(f"RunLock already held on {self._lock_path}")
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Open in append+ mode so a contending caller never truncates the active holder's PID file.
        handle = self._lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
                raise BacktestLockError(f"Backtest lock already held: {self._lock_path}") from exc
            raise
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        self._handle = handle
        return self

    def release(self) -> None:
        if self._handle is None:
            return
        handle = self._handle
        self._handle = None
        try:
            # Never unlink the lockfile inode: unlinking introduces a POSIX flock race between waiters.
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self) -> RunLock:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
