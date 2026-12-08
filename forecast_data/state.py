"""SQLite WAL state database (schema v2) for live buffers, dimensions, and audits.

User docs:
    Construct `StateDb(db_path)` to open or initialize `state.sqlite` in WAL
    mode with idempotent upserts for `live_observations`, tall
    `live_covariates`, `entities`, generalized `entity_hierarchy`,
    `checkpoints`, source-keyed `reconciliation_audit`, `ingest_runs`, and
    `backup_history`. Opening a pre-v2 database raises `SchemaVersionError`.

Maintainer docs:
    Depends only on stdlib (`sqlite3`, `json`, `pathlib`) and
    `forecast_data.models`. Upserts on `live_observations` and
    `live_covariates` enforce `reconciled` winning over `live` so late live
    polls never downgrade reconciled historical data.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from forecast_data.models import (
    SCHEMA_VERSION,
    Covariate,
    Entity,
    HierarchyEntry,
    Observation,
    Quality,
    SchemaVersionError,
    validate_source_id,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT NOT NULL PRIMARY KEY, value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS live_observations (
    timestamp_utc INTEGER NOT NULL, source TEXT NOT NULL, entity_id TEXT NOT NULL,
    load_kw REAL, is_missing INTEGER NOT NULL, quality TEXT NOT NULL,
    PRIMARY KEY (source, entity_id, timestamp_utc)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_live_obs_source_ts ON live_observations (source, timestamp_utc);

CREATE TABLE IF NOT EXISTS live_covariates (
    timestamp_utc INTEGER NOT NULL, source TEXT NOT NULL, entity_id TEXT NOT NULL,
    name TEXT NOT NULL, value REAL NOT NULL, quality TEXT NOT NULL,
    PRIMARY KEY (source, entity_id, timestamp_utc, name)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_live_cov_source_ts ON live_covariates (source, timestamp_utc);

CREATE TABLE IF NOT EXISTS entities (
    source TEXT NOT NULL, entity_id TEXT NOT NULL, name TEXT NOT NULL,
    metadata_json TEXT NOT NULL, first_seen_utc INTEGER, last_seen_utc INTEGER,
    PRIMARY KEY (source, entity_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS entity_hierarchy (
    source TEXT NOT NULL, entity_id TEXT NOT NULL, level TEXT NOT NULL,
    group_key TEXT NOT NULL, start_date TEXT NOT NULL, end_date TEXT,
    include_in_parent_rollup INTEGER NOT NULL,
    PRIMARY KEY (source, entity_id, level, start_date, group_key)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_entity_hier_source_level ON entity_hierarchy (source, level, group_key);

CREATE TABLE IF NOT EXISTS checkpoints (
    source TEXT NOT NULL, scope TEXT NOT NULL, cursor_key TEXT NOT NULL,
    status TEXT NOT NULL, updated_utc INTEGER NOT NULL, detail TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (source, scope, cursor_key)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS reconciliation_audit (
    source TEXT NOT NULL, trading_date TEXT NOT NULL, reconciled_utc INTEGER NOT NULL,
    matched_slots INTEGER NOT NULL, missing_live_slots INTEGER NOT NULL,
    max_abs_diff_kw REAL, mean_abs_diff_kw REAL,
    PRIMARY KEY (source, trading_date)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, command TEXT NOT NULL, source TEXT NOT NULL,
    started_utc INTEGER NOT NULL, finished_utc INTEGER, status TEXT NOT NULL,
    rows_written INTEGER NOT NULL DEFAULT 0, detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS backup_history (
    snapshot_id TEXT NOT NULL PRIMARY KEY, created_utc INTEGER NOT NULL, bucket_uri TEXT NOT NULL,
    file_count INTEGER NOT NULL, total_bytes INTEGER NOT NULL, manifest_sha256 TEXT NOT NULL
);
"""

_UPSERT_OBS_SQL = """
INSERT INTO live_observations (timestamp_utc, source, entity_id, load_kw, is_missing, quality)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (source, entity_id, timestamp_utc) DO UPDATE SET
    load_kw = excluded.load_kw, is_missing = excluded.is_missing, quality = excluded.quality
WHERE live_observations.quality != 'reconciled' OR excluded.quality = 'reconciled'
"""

_UPSERT_COV_SQL = """
INSERT INTO live_covariates (timestamp_utc, source, entity_id, name, value, quality)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (source, entity_id, timestamp_utc, name) DO UPDATE SET
    value = excluded.value, quality = excluded.quality
WHERE live_covariates.quality != 'reconciled' OR excluded.quality = 'reconciled'
"""

_UPSERT_ENTITY_SQL = """
INSERT INTO entities (source, entity_id, name, metadata_json, first_seen_utc, last_seen_utc)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT (source, entity_id) DO UPDATE SET
    name = excluded.name,
    metadata_json = CASE WHEN excluded.metadata_json = '{}' THEN entities.metadata_json ELSE excluded.metadata_json END,
    first_seen_utc = CASE
        WHEN entities.first_seen_utc IS NULL THEN excluded.first_seen_utc
        WHEN excluded.first_seen_utc IS NULL THEN entities.first_seen_utc
        ELSE MIN(entities.first_seen_utc, excluded.first_seen_utc) END,
    last_seen_utc = CASE
        WHEN entities.last_seen_utc IS NULL THEN excluded.last_seen_utc
        WHEN excluded.last_seen_utc IS NULL THEN entities.last_seen_utc
        ELSE MAX(entities.last_seen_utc, excluded.last_seen_utc) END
"""


@dataclass(frozen=True)
class Checkpoint:
    source: str
    scope: str
    cursor_key: str
    status: str
    updated_utc: int
    detail: str = ""


@dataclass(frozen=True)
class ReconciliationAudit:
    source: str
    trading_date: date
    reconciled_utc: int
    matched_slots: int
    missing_live_slots: int
    max_abs_diff_kw: float | None
    mean_abs_diff_kw: float | None

    def __post_init__(self) -> None:
        validate_source_id(self.source)


@dataclass(frozen=True)
class IngestRun:
    run_id: int
    command: str
    source: str
    started_utc: int
    finished_utc: int | None
    status: str
    rows_written: int
    detail: str


@dataclass(frozen=True)
class BackupRecord:
    snapshot_id: str
    created_utc: int
    bucket_uri: str
    file_count: int
    total_bytes: int
    manifest_sha256: str


def _row_to_entity(row: tuple[Any, ...]) -> Entity:
    meta = tuple(sorted((str(k), str(v)) for k, v in json.loads(str(row[3])).items()))
    return Entity(
        str(row[0]), str(row[1]), str(row[2]), meta,
        first_seen_utc=None if row[4] is None else int(row[4]),
        last_seen_utc=None if row[5] is None else int(row[5]),
    )


def _row_to_hierarchy(row: tuple[object, ...]) -> HierarchyEntry:
    return HierarchyEntry(
        source=str(row[0]), entity_id=str(row[1]), level=str(row[2]), group_key=str(row[3]),
        start_date=date.fromisoformat(str(row[4])),
        end_date=None if row[5] is None else date.fromisoformat(str(row[5])),
        include_in_parent_rollup=bool(row[6]),
    )


def _check_or_init_v2(con: sqlite3.Connection, db_path: pathlib.Path) -> None:
    tables = {
        str(r[0]) for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    if tables:
        ver_row = (
            con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
            if "schema_meta" in tables else None
        )
        found = None if ver_row is None else str(ver_row[0])
        if found != str(SCHEMA_VERSION):
            raise SchemaVersionError(
                f"Incompatible state.sqlite schema at {db_path} (found {found or 'v1'}, expected v{SCHEMA_VERSION}). "
                "Delete the old v1 data directory and re-run backfill."
            )
    con.executescript(_SCHEMA_SQL)
    con.execute("INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    con.commit()


class StateDb:
    """SQLite WAL state store for live observations, tall covariates, dimensions, and metadata."""

    def __init__(self, db_path: pathlib.Path | str) -> None:
        self.path = pathlib.Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.path, timeout=30.0)
        try:
            # Incremental auto_vacuum lets periodic compaction shrink state.sqlite on disk.
            self._con.execute("PRAGMA auto_vacuum=INCREMENTAL")
            # WAL avoids reader/writer lock contention between pollers and the web UI.
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
            self._con.execute("PRAGMA busy_timeout=10000")
            _check_or_init_v2(self._con, self.path)
        except Exception:
            self._con.close()
            raise

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> StateDb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _write(self, sql: str, params: tuple[object, ...]) -> int:
        with self._con:
            lastrowid = self._con.execute(sql, params).lastrowid
            return 0 if lastrowid is None else int(lastrowid)

    def _executemany(self, sql: str, params: list[tuple[object, ...]]) -> int:
        if not params:
            return 0
        with self._con:
            self._con.executemany(sql, params)
        return len(params)

    def upsert_observations(self, rows: Iterable[Observation]) -> int:
        return self._executemany(_UPSERT_OBS_SQL, [
            (o.timestamp_utc, o.source, o.entity_id, o.load_kw, int(o.is_missing), o.quality.value)
            for o in rows
        ])

    def fetch_live_observations(
        self, source: str, start_utc: int, end_utc: int, *, quality: Quality | None = None
    ) -> tuple[Observation, ...]:
        src = validate_source_id(source)
        sql = (
            "SELECT timestamp_utc, source, entity_id, load_kw, is_missing, quality "
            "FROM live_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ?"
        )
        args: list[object] = [src, start_utc, end_utc]
        if quality is not None:
            sql += " AND quality = ?"
            args.append(quality.value)
        rows = self._con.execute(f"{sql} ORDER BY timestamp_utc, entity_id", args).fetchall()
        return tuple(Observation(int(r[0]), str(r[1]), str(r[2]), r[3], bool(r[4]), Quality(r[5])) for r in rows)

    def upsert_covariates(self, rows: Iterable[Covariate]) -> int:
        return self._executemany(_UPSERT_COV_SQL, [
            (c.timestamp_utc, c.source, c.entity_id, c.name, c.value, c.quality.value)
            for c in rows
        ])

    def fetch_live_covariates(
        self, source: str, start_utc: int, end_utc: int, *, name: str | None = None, quality: Quality | None = None
    ) -> tuple[Covariate, ...]:
        src = validate_source_id(source)
        sql = (
            "SELECT timestamp_utc, source, entity_id, name, value, quality "
            "FROM live_covariates WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ?"
        )
        args: list[object] = [src, start_utc, end_utc]
        if name is not None:
            sql += " AND name = ?"
            args.append(name)
        if quality is not None:
            sql += " AND quality = ?"
            args.append(quality.value)
        rows = self._con.execute(f"{sql} ORDER BY timestamp_utc, entity_id, name", args).fetchall()
        return tuple(Covariate(int(r[0]), str(r[1]), str(r[2]), str(r[3]), float(r[4]), Quality(r[5])) for r in rows)

    def upsert_entities(self, rows: Iterable[Entity]) -> int:
        return self._executemany(_UPSERT_ENTITY_SQL, [
            (
                e.source, e.entity_id, e.name, json.dumps(e.metadata_dict, sort_keys=True),
                e.first_seen_utc, e.last_seen_utc,
            )
            for e in rows
        ])

    def list_entities(self, source: str | None = None) -> tuple[Entity, ...]:
        sql = "SELECT source, entity_id, name, metadata_json, first_seen_utc, last_seen_utc FROM entities"
        args: tuple[object, ...] = (validate_source_id(source),) if source is not None else ()
        if source is not None:
            sql += " WHERE source = ?"
        return tuple(_row_to_entity(r) for r in self._con.execute(f"{sql} ORDER BY source, entity_id", args).fetchall())

    def replace_entity_hierarchy(self, source: str, rows: Iterable[HierarchyEntry]) -> int:
        src = validate_source_id(source)
        items = list(rows)
        if any(r.source != src for r in items):
            raise ValueError(f"All HierarchyEntry rows must belong to source {src!r}")
        params = [
            (
                r.source, r.entity_id, r.level, r.group_key, r.start_date.isoformat(),
                None if r.end_date is None else r.end_date.isoformat(), int(r.include_in_parent_rollup),
            )
            for r in items
        ]
        with self._con:
            self._con.execute("DELETE FROM entity_hierarchy WHERE source = ?", (src,))
            self._con.executemany("INSERT OR REPLACE INTO entity_hierarchy VALUES (?, ?, ?, ?, ?, ?, ?)", params)
        return len(params)

    def list_entity_hierarchy(
        self, source: str | None = None, *, level: str | None = None
    ) -> tuple[HierarchyEntry, ...]:
        sql = (
            "SELECT source, entity_id, level, group_key, start_date, end_date, include_in_parent_rollup "
            "FROM entity_hierarchy"
        )
        clauses: list[str] = []
        args: list[object] = []
        if source is not None:
            clauses.append("source = ?")
            args.append(validate_source_id(source))
        if level is not None:
            clauses.append("level = ?")
            args.append(level)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._con.execute(f"{sql} ORDER BY source, entity_id, level, start_date, group_key", args).fetchall()
        return tuple(_row_to_hierarchy(r) for r in rows)

    def set_checkpoint(
        self, source: str, scope: str, cursor_key: str, status: str, updated_utc: int, detail: str = ""
    ) -> None:
        self._write(
            "INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?, ?, ?)",
            (validate_source_id(source), scope, cursor_key, status, updated_utc, detail),
        )

    def set_checkpoints(self, rows: Iterable[tuple[str, str, str, str, int, str]]) -> int:
        return self._executemany(
            "INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?, ?, ?)",
            [(validate_source_id(src), scope, key, status, ts, detail) for src, scope, key, status, ts, detail in rows],
        )

    def get_checkpoint(self, source: str, scope: str, cursor_key: str) -> Checkpoint | None:
        row = self._con.execute(
            "SELECT source, scope, cursor_key, status, updated_utc, detail FROM checkpoints "
            "WHERE source = ? AND scope = ? AND cursor_key = ?",
            (validate_source_id(source), scope, cursor_key),
        ).fetchone()
        return None if row is None else Checkpoint(str(row[0]), str(row[1]), str(row[2]), str(row[3]), int(row[4]), str(row[5]))

    def list_completed_keys(self, source: str, scope: str) -> frozenset[str]:
        rows = self._con.execute(
            "SELECT cursor_key FROM checkpoints WHERE source = ? AND scope = ? AND status = 'done'",
            (validate_source_id(source), scope),
        ).fetchall()
        return frozenset(str(r[0]) for r in rows)

    def record_reconciliation_audit(self, audit: ReconciliationAudit) -> None:
        self._write(
            "INSERT OR REPLACE INTO reconciliation_audit VALUES (?, ?, ?, ?, ?, ?, ?)",
            (audit.source, audit.trading_date.isoformat(), audit.reconciled_utc, audit.matched_slots,
             audit.missing_live_slots, audit.max_abs_diff_kw, audit.mean_abs_diff_kw),
        )

    def list_reconciliation_audits(self, source: str | None = None) -> tuple[ReconciliationAudit, ...]:
        sql = (
            "SELECT source, trading_date, reconciled_utc, matched_slots, missing_live_slots, "
            "max_abs_diff_kw, mean_abs_diff_kw FROM reconciliation_audit"
        )
        args: tuple[object, ...] = (validate_source_id(source),) if source is not None else ()
        if source is not None:
            sql += " WHERE source = ?"
        rows = self._con.execute(f"{sql} ORDER BY source, trading_date", args).fetchall()
        return tuple(
            ReconciliationAudit(str(r[0]), date.fromisoformat(str(r[1])), int(r[2]), int(r[3]), int(r[4]), r[5], r[6])
            for r in rows
        )

    def start_ingest_run(self, command: str, source: str, started_utc: int) -> int:
        return self._write(
            "INSERT INTO ingest_runs (command, source, started_utc, status) VALUES (?, ?, ?, 'running')",
            (command, source, started_utc),
        )

    def finish_ingest_run(
        self, run_id: int, finished_utc: int, status: str, rows_written: int, detail: str = ""
    ) -> None:
        self._write(
            "UPDATE ingest_runs SET finished_utc = ?, status = ?, rows_written = ?, detail = ? WHERE run_id = ?",
            (finished_utc, status, rows_written, detail, run_id),
        )

    def list_ingest_runs(self) -> tuple[IngestRun, ...]:
        rows = self._con.execute(
            "SELECT run_id, command, source, started_utc, finished_utc, status, rows_written, detail "
            "FROM ingest_runs ORDER BY run_id"
        ).fetchall()
        return tuple(IngestRun(int(r[0]), str(r[1]), str(r[2]), int(r[3]), r[4], str(r[5]), int(r[6]), str(r[7])) for r in rows)

    def record_backup(self, record: BackupRecord) -> None:
        self._write(
            "INSERT OR REPLACE INTO backup_history VALUES (?, ?, ?, ?, ?, ?)",
            (record.snapshot_id, record.created_utc, record.bucket_uri,
             record.file_count, record.total_bytes, record.manifest_sha256),
        )

    def list_backups(self) -> tuple[BackupRecord, ...]:
        rows = self._con.execute(
            "SELECT snapshot_id, created_utc, bucket_uri, file_count, total_bytes, manifest_sha256 "
            "FROM backup_history ORDER BY created_utc"
        ).fetchall()
        return tuple(BackupRecord(str(r[0]), int(r[1]), str(r[2]), int(r[3]), int(r[4]), str(r[5])) for r in rows)
