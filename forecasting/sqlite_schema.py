from __future__ import annotations

from dataclasses import dataclass
import os
import pathlib
import sqlite3
import tempfile
from typing import Final

from forecasting.canonical import CANONICAL_HORIZON_SECONDS

FORECASTING_SCHEMA_V1: Final[int] = 1
FORECASTING_SCHEMA_VERSION: Final[int] = 2
_SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[int]] = frozenset({FORECASTING_SCHEMA_V1, FORECASTING_SCHEMA_VERSION})

_DDL_STATEMENTS: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS forecasting_schema_meta (
        key TEXT NOT NULL PRIMARY KEY,
        value TEXT NOT NULL
    ) WITHOUT ROWID
    """,
    f"""
    CREATE TABLE IF NOT EXISTS active_forecaster_schedule (
        horizon_seconds INTEGER NOT NULL DEFAULT {CANONICAL_HORIZON_SECONDS},
        effective_from_utc INTEGER NOT NULL,
        forecaster_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        params_json TEXT NOT NULL,
        artifact_id TEXT,
        recorded_at_utc INTEGER NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (horizon_seconds, effective_from_utc)
    ) WITHOUT ROWID
    """,
    """
    CREATE TABLE IF NOT EXISTS issued_forecasts (
        series_id TEXT NOT NULL,
        origin_utc INTEGER NOT NULL,
        horizon_seconds INTEGER NOT NULL,
        target_quantile REAL NOT NULL,
        target_utc INTEGER NOT NULL,
        forecaster_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        predicted_kw REAL,
        issued_at_utc INTEGER NOT NULL,
        is_backfill INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (series_id, origin_utc, horizon_seconds, target_quantile)
    ) WITHOUT ROWID
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_issued_forecasts_target
        ON issued_forecasts (series_id, horizon_seconds, target_quantile, target_utc)
    """,
)


class ForecastingSchemaError(RuntimeError):
    pass


@dataclass(frozen=True)
class MigrationResult:

    db_path: pathlib.Path
    from_version: int
    to_version: int
    backup_path: pathlib.Path | None
    migrated_schedule_rows: int
    already_current: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "dbPath": str(self.db_path),
            "fromVersion": self.from_version,
            "toVersion": self.to_version,
            "backupPath": None if self.backup_path is None else str(self.backup_path),
            "migratedScheduleRows": self.migrated_schedule_rows,
            "alreadyCurrent": self.already_current,
        }


def _existing_tables(con: sqlite3.Connection) -> set[str]:
    rows = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
    return {str(row[0]) for row in rows}


def _detect_existing_schema_version(con: sqlite3.Connection, db_path: pathlib.Path) -> int | None:
    tables = _existing_tables(con)
    if not tables:
        return None
    ver_row = (
        con.execute("SELECT value FROM forecasting_schema_meta WHERE key = 'schema_version'").fetchone()
        if "forecasting_schema_meta" in tables
        else None
    )
    found = None if ver_row is None else str(ver_row[0])
    try:
        parsed = int(found) if found is not None else None
    except ValueError:
        parsed = None
    if parsed not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ForecastingSchemaError(
            f"Incompatible forecasting.sqlite schema at {db_path} "
            f"(found {found or 'unknown'}, expected v{FORECASTING_SCHEMA_V1} or v{FORECASTING_SCHEMA_VERSION})"
        )
    return parsed


def read_forecasting_schema_version(con: sqlite3.Connection) -> int:
    row = con.execute("SELECT value FROM forecasting_schema_meta WHERE key = 'schema_version'").fetchone()
    if row is None:
        raise ForecastingSchemaError("Missing schema_version in forecasting_schema_meta")
    try:
        parsed = int(str(row[0]))
    except ValueError as exc:
        raise ForecastingSchemaError(f"Invalid schema_version {row[0]!r}") from exc
    if parsed not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ForecastingSchemaError(f"Unsupported schema_version {parsed}")
    return parsed


def _check_or_init_schema(con: sqlite3.Connection, db_path: pathlib.Path) -> None:
    con.execute("BEGIN IMMEDIATE")
    try:
        existing = _detect_existing_schema_version(con, db_path)
        if existing == FORECASTING_SCHEMA_V1:
            con.execute("COMMIT")
            return
        for ddl in _DDL_STATEMENTS:
            con.execute(ddl)
        con.execute(
            "INSERT OR REPLACE INTO forecasting_schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(FORECASTING_SCHEMA_VERSION),),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def _connect_raw(path: pathlib.Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA synchronous = NORMAL")
    con.execute("PRAGMA busy_timeout = 30000")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def open_forecasting_db(db_path: pathlib.Path | str) -> sqlite3.Connection:
    path = pathlib.Path(db_path)
    con = _connect_raw(path)
    try:
        _check_or_init_schema(con, path)
    except Exception:
        con.close()
        raise
    return con


def _write_v1_backup(src_con: sqlite3.Connection, db_path: pathlib.Path) -> pathlib.Path:
    backup_path = db_path.with_name(f"{db_path.name}.v1.bak")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{backup_path.name}.", suffix=".tmp", dir=db_path.parent)
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        dst_con = sqlite3.connect(str(tmp_path), timeout=30.0)
        try:
            src_con.backup(dst_con)
        finally:
            dst_con.close()
        os.replace(tmp_path, backup_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return backup_path


_MIGRATE_CREATE_V2_SQL: Final[str] = f"""
    CREATE TABLE active_forecaster_schedule_v2 (
        horizon_seconds INTEGER NOT NULL DEFAULT {CANONICAL_HORIZON_SECONDS},
        effective_from_utc INTEGER NOT NULL,
        forecaster_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        params_json TEXT NOT NULL,
        artifact_id TEXT,
        recorded_at_utc INTEGER NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (horizon_seconds, effective_from_utc)
    ) WITHOUT ROWID
"""
_MIGRATE_COPY_V2_SQL: Final[str] = f"""
    INSERT INTO active_forecaster_schedule_v2 (
        horizon_seconds, effective_from_utc, forecaster_id, model_name, model_version,
        params_json, artifact_id, recorded_at_utc, reason
    )
    SELECT {CANONICAL_HORIZON_SECONDS}, effective_from_utc, forecaster_id, model_name,
           model_version, params_json, artifact_id, recorded_at_utc, reason
    FROM active_forecaster_schedule
"""


def _apply_v1_to_v2_ddl(con: sqlite3.Connection) -> int:
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(_MIGRATE_CREATE_V2_SQL)
        con.execute(_MIGRATE_COPY_V2_SQL)
        count_row = con.execute("SELECT COUNT(*) FROM active_forecaster_schedule_v2").fetchone()
        migrated = 0 if count_row is None else int(count_row[0])
        con.execute("DROP TABLE active_forecaster_schedule")
        con.execute("ALTER TABLE active_forecaster_schedule_v2 RENAME TO active_forecaster_schedule")
        con.execute(
            "INSERT OR REPLACE INTO forecasting_schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(FORECASTING_SCHEMA_VERSION),),
        )
        con.execute("COMMIT")
        return migrated
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def migrate_forecasting_db(db_path: pathlib.Path | str) -> MigrationResult:
    path = pathlib.Path(db_path)
    if not path.exists():
        con = open_forecasting_db(path)
        con.close()
        return MigrationResult(path, FORECASTING_SCHEMA_VERSION, FORECASTING_SCHEMA_VERSION, None, 0, True)
    con = _connect_raw(path)
    try:
        existing = _detect_existing_schema_version(con, path)
        if existing is None:
            _check_or_init_schema(con, path)
            return MigrationResult(path, FORECASTING_SCHEMA_VERSION, FORECASTING_SCHEMA_VERSION, None, 0, True)
        if existing == FORECASTING_SCHEMA_VERSION:
            return MigrationResult(path, FORECASTING_SCHEMA_VERSION, FORECASTING_SCHEMA_VERSION, None, 0, True)
        backup_path = _write_v1_backup(con, path)
        migrated = _apply_v1_to_v2_ddl(con)
        return MigrationResult(path, FORECASTING_SCHEMA_V1, FORECASTING_SCHEMA_VERSION, backup_path, migrated, False)
    finally:
        con.close()
