"""SQLite WAL schema and connection initializer for `forecasting.sqlite`.

User docs:
    Call `open_forecasting_db(db_path)` to open or initialize the durable
    `forecasting.sqlite` database in WAL mode with schema-version enforcement
    (`FORECASTING_SCHEMA_VERSION = 1`). Incompatible existing databases raise
    `ForecastingSchemaError`.

Maintainer docs:
    Leaf SQLite module shared by `SqliteForecasterScheduleStore` and
    `SqliteForecastLogStore` so both stores initialize identical tables,
    indexes, and pragmas (`WAL`, `synchronous=NORMAL`, `busy_timeout=30000`)
    with `isolation_level=None` for explicit `BEGIN IMMEDIATE` transactions.
"""
from __future__ import annotations

import pathlib
import sqlite3
from typing import Final

FORECASTING_SCHEMA_VERSION: Final[int] = 1

_DDL_STATEMENTS: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS forecasting_schema_meta (
        key TEXT NOT NULL PRIMARY KEY,
        value TEXT NOT NULL
    ) WITHOUT ROWID
    """,
    """
    CREATE TABLE IF NOT EXISTS active_forecaster_schedule (
        effective_from_utc INTEGER NOT NULL PRIMARY KEY,
        forecaster_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        params_json TEXT NOT NULL,
        artifact_id TEXT,
        recorded_at_utc INTEGER NOT NULL,
        reason TEXT NOT NULL DEFAULT ''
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
    """Raised when opening a forecasting SQLite database with an incompatible schema version."""


def _verify_existing_schema_version(con: sqlite3.Connection, db_path: pathlib.Path) -> None:
    tables = {
        str(row[0])
        for row in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    if not tables:
        return
    ver_row = (
        con.execute("SELECT value FROM forecasting_schema_meta WHERE key = 'schema_version'").fetchone()
        if "forecasting_schema_meta" in tables
        else None
    )
    found = None if ver_row is None else str(ver_row[0])
    if found != str(FORECASTING_SCHEMA_VERSION):
        raise ForecastingSchemaError(
            f"Incompatible forecasting.sqlite schema at {db_path} "
            f"(found {found or 'unknown'}, expected v{FORECASTING_SCHEMA_VERSION})"
        )


def _check_or_init_schema(con: sqlite3.Connection, db_path: pathlib.Path) -> None:
    con.execute("BEGIN IMMEDIATE")
    try:
        _verify_existing_schema_version(con, db_path)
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


def open_forecasting_db(db_path: pathlib.Path | str) -> sqlite3.Connection:
    """Open or initialize `forecasting.sqlite` in WAL mode and verify schema version."""
    path = pathlib.Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use autocommit mode so stores explicitly bracket writes with BEGIN IMMEDIATE.
    con = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    try:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
        con.execute("PRAGMA busy_timeout = 30000")
        con.execute("PRAGMA foreign_keys = ON")
        _check_or_init_schema(con, path)
    except Exception:
        con.close()
        raise
    return con
