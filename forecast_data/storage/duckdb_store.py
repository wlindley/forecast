"""Hive-partitioned zstd Parquet writers, SQLite compaction, and unified DuckDB views (v2).

User docs:
    Construct `DuckDbParquetStore(data_dir)` to atomically write monthly
    zstd-compressed Parquet partitions (`write_observations`,
    `write_covariates`, or `open_backfill_writer` for direct disk-staged
    monthly backfill flushes), compact rows from `state.sqlite`
    (`compact_from_sqlite`), open scoped unified in-memory DuckDB views
    (`open_query_connection`), read catalog tables directly from SQLite
    (`read_entities`, `read_entity_hierarchy`), and inspect per-source freshness
    from Parquet footers (`inspect_source_freshness`).

Maintainer docs:
    Depends only on `forecast_data.models`, `duckdb`, and Python stdlib
    (no import of `state.py`, preserving the strict one-way DAG). Enforces
    schema v2 on both `state.sqlite` (`schema_meta`) and covariate Parquet
    files (`SchemaVersionError`). Covariate partitions sort by
    `(name, entity_id, timestamp_utc)` for predicate pushdown and compression.
    `compact_from_sqlite` streams one `(source, year, month)` partition at a
    time directly from attached SQLite into zstd Parquet with bounded DuckDB
    memory and disk spill so multi-year backfills stay within small-VM RAM.
    `open_query_connection` disables `preserve_insertion_order` and scopes
    `QUALIFY` deduplication solely to `(source, year, month)` timestamp slices
    that actually overlap SQLite live buffers, keeping full-dataset scans
    (e.g. `verify`, `/api/health`) streaming in O(1) memory. When `data_dir` or
    `state.sqlite` is read-only (e.g. systemd `ReadOnlyPaths`), read-only paths
    stage a private writable copy of `state.sqlite` (plus `-wal` if readable)
    under `tempfile.gettempdir()`, cached by `(mtime_ns, size)` fingerprint and
    cleaned up via `weakref.finalize` or `close()`.
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import pathlib
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
import weakref
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import duckdb

from forecast_common.validation import require_pos_int
from forecast_data.models import (
    SCHEMA_VERSION, BackupRecord, Covariate, Entity, HierarchyEntry, IngestRun,
    Observation, ReconciliationAudit, SchemaVersionError,
    validate_identifier, validate_source_id,
)
from forecast_data.storage.query_helpers import (
    ResolvedHierarchySpan,
    hier_join_clauses,
    load_hier_map,
    query_cohort_size,
    resolve_hierarchy_intervals,
    sql_quote,
)

DEFAULT_DUCKDB_MEMORY_LIMIT_MB = 512
DEFAULT_DUCKDB_THREADS = 2
_MIN_DUCKDB_MEMORY_LIMIT_MB = 64
_RO_SQLITE_STAGE_PREFIX = "forecast_sqlite_ro_"
_RO_SQLITE_MAX_RETRIES = 3
_RO_SQLITE_RETRY_DELAY_S = 0.05

_FileSig = tuple[int, int]
_SqliteFingerprint = tuple[_FileSig, _FileSig | None]

_OBS_COLS = (
    ("timestamp_utc", "BIGINT"), ("entity_id", "VARCHAR"),
    ("load_kw", "DOUBLE"), ("is_missing", "BOOLEAN"), ("quality", "VARCHAR"),
)
_COV_COLS = (
    ("timestamp_utc", "BIGINT"), ("entity_id", "VARCHAR"), ("name", "VARCHAR"),
    ("value", "DOUBLE"), ("quality", "VARCHAR"),
)
_COV_COL_NAMES = tuple(name for name, _ in _COV_COLS)
_EMPTY_OBS_SQL = (
    "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS source, "
    "CAST(NULL AS VARCHAR) AS entity_id, CAST(NULL AS DOUBLE) AS load_kw, "
    "CAST(NULL AS BOOLEAN) AS is_missing, CAST(NULL AS VARCHAR) AS quality WHERE FALSE"
)
_EMPTY_COV_SQL = (
    "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS source, "
    "CAST(NULL AS VARCHAR) AS entity_id, CAST(NULL AS VARCHAR) AS name, "
    "CAST(NULL AS DOUBLE) AS value, CAST(NULL AS VARCHAR) AS quality WHERE FALSE"
)
_EMPTY_ENTITIES_SQL = (
    "SELECT CAST(NULL AS VARCHAR) AS source, CAST(NULL AS VARCHAR) AS entity_id, "
    "CAST(NULL AS VARCHAR) AS name, CAST(NULL AS VARCHAR) AS metadata_json, "
    "CAST(NULL AS BIGINT) AS first_seen_utc, CAST(NULL AS BIGINT) AS last_seen_utc WHERE FALSE"
)
_EMPTY_HIER_SQL = (
    "SELECT CAST(NULL AS VARCHAR) AS source, CAST(NULL AS VARCHAR) AS entity_id, "
    "CAST(NULL AS VARCHAR) AS level, CAST(NULL AS VARCHAR) AS group_key, "
    "CAST(NULL AS VARCHAR) AS start_date, CAST(NULL AS VARCHAR) AS end_date, "
    "CAST(NULL AS INTEGER) AS include_in_parent_rollup WHERE FALSE"
)


@dataclass(frozen=True)
class CompactionSummary:
    observations_compacted: int
    covariates_compacted: int
    partitions_written: int


@dataclass(frozen=True)
class SourceFreshnessStats:
    source: str
    earliest_utc: int | None
    latest_utc: int | None
    observation_count: int
    entity_count: int


@dataclass(frozen=True)
class _DatasetCompactSpec:
    dataset: str
    table: str
    columns: tuple[tuple[str, str], ...]
    sqlite_select_sql: str
    dedupe_cols: str
    order_cols: str


_OBS_COMPACT_SPEC = _DatasetCompactSpec(
    "observations", "live_observations", _OBS_COLS,
    "CAST(timestamp_utc AS BIGINT) AS timestamp_utc, CAST(entity_id AS VARCHAR) AS entity_id, "
    "CAST(load_kw AS DOUBLE) AS load_kw, CAST(is_missing != 0 AS BOOLEAN) AS is_missing, "
    "CAST(quality AS VARCHAR) AS quality",
    "entity_id, timestamp_utc", "entity_id, timestamp_utc",
)
_COV_COMPACT_SPEC = _DatasetCompactSpec(
    "covariates", "live_covariates", _COV_COLS,
    "CAST(timestamp_utc AS BIGINT) AS timestamp_utc, CAST(entity_id AS VARCHAR) AS entity_id, "
    "CAST(name AS VARCHAR) AS name, CAST(value AS DOUBLE) AS value, "
    "CAST(quality AS VARCHAR) AS quality",
    "entity_id, timestamp_utc, name", "name, entity_id, timestamp_utc",
)


@dataclass(frozen=True)
class _UnifiedViewSpec:
    parquet_select: str
    sqlite_select: str
    sqlite_table: str
    out_cols: str
    partition_cols: str
    empty_sql: str


_OBS_VIEW_SPEC = _UnifiedViewSpec(
    parquet_select="timestamp_utc, CAST(source AS VARCHAR) AS source, entity_id, load_kw, is_missing, quality",
    sqlite_select="timestamp_utc, source, entity_id, load_kw, (is_missing != 0) AS is_missing, quality",
    sqlite_table="live_observations",
    out_cols="timestamp_utc, source, entity_id, load_kw, is_missing, quality",
    partition_cols="source, entity_id, timestamp_utc",
    empty_sql=_EMPTY_OBS_SQL,
)
_COV_VIEW_SPEC = _UnifiedViewSpec(
    parquet_select="timestamp_utc, CAST(source AS VARCHAR) AS source, entity_id, name, value, quality",
    sqlite_select="timestamp_utc, source, entity_id, name, value, quality",
    sqlite_table="live_covariates",
    out_cols="timestamp_utc, source, entity_id, name, value, quality",
    partition_cols="source, entity_id, timestamp_utc, name",
    empty_sql=_EMPTY_COV_SQL,
)


_qpath = sql_quote


def _validate_duckdb_limits(memory_limit_mb: int, threads: int) -> tuple[int, int]:
    if isinstance(memory_limit_mb, bool) or not isinstance(memory_limit_mb, int) or memory_limit_mb < _MIN_DUCKDB_MEMORY_LIMIT_MB:
        raise ValueError(f"memory_limit_mb must be an int >= {_MIN_DUCKDB_MEMORY_LIMIT_MB}, got {memory_limit_mb!r}")
    return memory_limit_mb, require_pos_int(threads, "threads")


def _configure_duckdb(
    con: duckdb.DuckDBPyConnection, *, memory_limit_mb: int, threads: int, temp_dir: pathlib.Path | None = None
) -> None:
    # Cap DuckDB RAM, disable insertion-order buffering, and enable disk spill
    # so scans/sorts/windows cannot OOM small shared VMs.
    con.execute(f"SET memory_limit = '{memory_limit_mb}MiB'")
    con.execute(f"SET threads = {threads}")
    con.execute("SET preserve_insertion_order = false")
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{_qpath(temp_dir)}'")


def _query_temp_dir(data_dir: pathlib.Path) -> pathlib.Path:
    """Prefer `<data_dir>/.duckdb_tmp` when `data_dir` exists and is writable, avoiding small `/tmp` tmpfs."""
    if data_dir.is_dir():
        candidate = data_dir / ".duckdb_tmp"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            if os.access(candidate, os.W_OK):
                return candidate
        except OSError:
            pass
    return pathlib.Path(tempfile.gettempdir())


def _make_connection_temp_dir(data_dir: pathlib.Path, prefix: str) -> tempfile.TemporaryDirectory[str]:
    # Concurrent DuckDB connections sharing one temp_directory segfault when spilling;
    # give every connection its own subdirectory under `_query_temp_dir`.
    return tempfile.TemporaryDirectory(prefix=prefix, dir=_query_temp_dir(data_dir))


def _close_scoped_connection(con: duckdb.DuckDBPyConnection, tmp_dir: tempfile.TemporaryDirectory[str]) -> None:
    try:
        con.close()
    finally:
        tmp_dir.cleanup()


class ScopedDuckDbConnection:
    """DuckDB connection proxy owning an isolated per-connection spill directory."""

    def __init__(self, con: duckdb.DuckDBPyConnection, tmp_dir: tempfile.TemporaryDirectory[str]) -> None:
        self._con = con
        self._finalizer = weakref.finalize(self, _close_scoped_connection, con, tmp_dir)

    def execute(self, query: str, parameters: object = None) -> duckdb.DuckDBPyConnection:
        return self._con.execute(query, parameters)

    def close(self) -> None:
        self._finalizer()

    def __enter__(self) -> ScopedDuckDbConnection:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._con, name)


def _month_bounds_utc(year: int, month: int) -> tuple[int, int]:
    start = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    end = int(datetime(next_year, next_month, 1, tzinfo=timezone.utc).timestamp())
    return start, end


class _MonthLookup:
    """Fast UTC `timestamp_utc -> (year, month)` resolver via cached month bounds."""

    def __init__(self) -> None:
        self._start = 0
        self._end = 0
        self._ym = (1970, 1)

    def resolve(self, timestamp_utc: int) -> tuple[int, int]:
        if self._start <= timestamp_utc < self._end:
            return self._ym
        dt = datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)
        self._ym = (dt.year, dt.month)
        self._start, self._end = _month_bounds_utc(dt.year, dt.month)
        return self._ym


def _verify_sqlite_v2(db_path: pathlib.Path) -> None:
    with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
        tables = {
            str(r[0]) for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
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


class _StagedSqliteCache:
    """Mutable holder for a store's private read-only SQLite copy, decoupled from `self` for `weakref.finalize`."""

    def __init__(self) -> None:
        self.fingerprint: _SqliteFingerprint | None = None
        self.tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.staged_path: pathlib.Path | None = None

    def matches(self, fp: _SqliteFingerprint) -> bool:
        return self.fingerprint == fp and self.staged_path is not None and self.staged_path.is_file()

    def replace(
        self, fp: _SqliteFingerprint, tmp_dir: tempfile.TemporaryDirectory[str], staged_path: pathlib.Path
    ) -> tempfile.TemporaryDirectory[str] | None:
        old = self.tmp_dir
        self.fingerprint = fp
        self.tmp_dir = tmp_dir
        self.staged_path = staged_path
        return old

    def clear(self) -> tempfile.TemporaryDirectory[str] | None:
        old = self.tmp_dir
        self.fingerprint = None
        self.tmp_dir = None
        self.staged_path = None
        return old


def _cleanup_staged_sqlite(cache: _StagedSqliteCache) -> None:
    old = cache.clear()
    if old is not None:
        old.cleanup()


def _is_writable_sqlite_store(data_dir: pathlib.Path, db_path: pathlib.Path) -> bool:
    return os.access(data_dir, os.W_OK) and os.access(db_path, os.W_OK)


def _sqlite_wal_path(db_path: pathlib.Path) -> pathlib.Path:
    return db_path.with_name(f"{db_path.name}-wal")


def _sqlite_read_fingerprint(db_path: pathlib.Path) -> _SqliteFingerprint:
    db_st = db_path.stat()
    wal_path = _sqlite_wal_path(db_path)
    wal_sig: _FileSig | None = None
    if os.access(wal_path, os.R_OK):
        try:
            wal_st = wal_path.stat()
            if wal_st.st_size > 0:
                wal_sig = (wal_st.st_mtime_ns, wal_st.st_size)
        except OSError:
            wal_sig = None
    return (db_st.st_mtime_ns, db_st.st_size), wal_sig


def _copy_private_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    # Copy bytes without preserving read-only source mode (e.g. 0o444) so SQLite can create WAL -shm.
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o600)


def _stage_readable_sqlite_once(
    db_path: pathlib.Path,
) -> tuple[_SqliteFingerprint, tempfile.TemporaryDirectory[str], pathlib.Path]:
    fp = _sqlite_read_fingerprint(db_path)
    # Allocate under tempfile.gettempdir() so systemd PrivateTmp isolates the private copy.
    tmp_dir = tempfile.TemporaryDirectory(prefix=_RO_SQLITE_STAGE_PREFIX)
    try:
        stage_root = pathlib.Path(tmp_dir.name)
        staged_db = stage_root / db_path.name
        _copy_private_file(db_path, staged_db)
        wal_src = _sqlite_wal_path(db_path)
        if os.access(wal_src, os.R_OK):
            staged_wal = stage_root / wal_src.name
            try:
                if wal_src.stat().st_size > 0:
                    _copy_private_file(wal_src, staged_wal)
            except (FileNotFoundError, PermissionError):
                staged_wal.unlink(missing_ok=True)
        _verify_sqlite_v2(staged_db)
    except Exception:
        tmp_dir.cleanup()
        raise
    return fp, tmp_dir, staged_db


def _stage_readable_sqlite_with_retry(
    db_path: pathlib.Path,
) -> tuple[_SqliteFingerprint, tempfile.TemporaryDirectory[str], pathlib.Path]:
    # Concurrent writer checkpoints or WAL rotations mid-copy can cause transient SQLite errors;
    # re-stage cleanly from scratch in a fresh temp directory up to _RO_SQLITE_MAX_RETRIES times.
    for _ in range(_RO_SQLITE_MAX_RETRIES):
        try:
            return _stage_readable_sqlite_once(db_path)
        except (sqlite3.DatabaseError, sqlite3.OperationalError):
            time.sleep(_RO_SQLITE_RETRY_DELAY_S)
    return _stage_readable_sqlite_once(db_path)


def _verify_parquet_schema(con: duckdb.DuckDBPyConnection, path_or_glob: str, expected_cols: Sequence[str]) -> None:
    sql = f"DESCRIBE SELECT * FROM read_parquet('{_qpath(path_or_glob)}', hive_partitioning=false)"
    cols = [str(r[0]) for r in con.execute(sql).fetchall()]
    if tuple(cols) != tuple(expected_cols):
        raise SchemaVersionError(
            f"Incompatible Parquet schema at {path_or_glob}: found {cols}, expected {list(expected_cols)} (v{SCHEMA_VERSION})."
        )


def _csv_col_spec(columns: Sequence[tuple[str, str]]) -> str:
    return "{" + ", ".join(f"'{name}': '{dtype}'" for name, dtype in columns) + "}"


def _build_merge_copy_sql(
    target: pathlib.Path, incoming_sql: str, tmp_parquet: pathlib.Path,
    columns: Sequence[tuple[str, str]], dedupe_cols: str, order_cols: str,
) -> str:
    col_names = ", ".join(name for name, _ in columns)
    if target.is_file():
        combined = f"SELECT {col_names}, 0 AS _prio FROM read_parquet('{_qpath(target)}') UNION ALL {incoming_sql}"
    else:
        combined = incoming_sql
    return (
        f"COPY (SELECT {col_names} FROM ({combined}) "
        f"QUALIFY row_number() OVER (PARTITION BY {dedupe_cols} "
        "ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _prio DESC) = 1 "
        f"ORDER BY {order_cols}) "
        f"TO '{_qpath(tmp_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def _merge_into_parquet_atomic(
    target: pathlib.Path, incoming_sql: str, columns: Sequence[tuple[str, str]],
    *, dedupe_cols: str, order_cols: str, memory_limit_mb: int, threads: int,
    attach_db_path: pathlib.Path | None = None, params: Sequence[object] = (),
) -> None:
    """Atomically merge `incoming_sql` with existing Parquet at `target` into zstd Parquet."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = target.parent / f".part.{os.getpid()}.{uuid.uuid4().hex}.parquet.tmp"
    expected_names = tuple(name for name, _ in columns)
    sql = _build_merge_copy_sql(target, incoming_sql, tmp_parquet, columns, dedupe_cols, order_cols)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as stage_dir:
            with duckdb.connect(":memory:") as con:
                _configure_duckdb(con, memory_limit_mb=memory_limit_mb, threads=threads, temp_dir=pathlib.Path(stage_dir))
                if target.is_file():
                    _verify_parquet_schema(con, str(target), expected_names)
                if attach_db_path is not None:
                    con.execute(f"ATTACH '{_qpath(attach_db_path)}' AS state_db (TYPE SQLITE, READ_ONLY)")
                con.execute(sql, list(params)) if params else con.execute(sql)
        os.replace(tmp_parquet, target)
    except Exception:
        tmp_parquet.unlink(missing_ok=True)
        raise


def _merge_csv_into_parquet(
    csv_path: pathlib.Path, target: pathlib.Path, columns: Sequence[tuple[str, str]],
    *, dedupe_cols: str, order_cols: str, memory_limit_mb: int, threads: int,
) -> None:
    """Atomically merge a staged headerless CSV into a monthly zstd Parquet partition."""
    col_names = ", ".join(name for name, _ in columns)
    incoming = (
        f"SELECT {col_names}, 1 AS _prio FROM read_csv('{_qpath(csv_path)}', "
        f"header=false, columns={_csv_col_spec(columns)})"
    )
    _merge_into_parquet_atomic(
        target, incoming, columns, dedupe_cols=dedupe_cols, order_cols=order_cols,
        memory_limit_mb=memory_limit_mb, threads=threads,
    )


def _write_partition_atomic(
    target: pathlib.Path, columns: Sequence[tuple[str, str]], rows: list[tuple[object, ...]],
    *, dedupe_cols: str, order_cols: str, memory_limit_mb: int, threads: int,
) -> None:
    """Merge `rows` with existing Parquet at `target` and swap atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage_dir:
        csv_path = pathlib.Path(stage_dir) / "incoming.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        _merge_csv_into_parquet(
            csv_path, target, columns, dedupe_cols=dedupe_cols, order_cols=order_cols,
            memory_limit_mb=memory_limit_mb, threads=threads,
        )


def _sqlite_filter_clause(cutoff_utc: int | None, only_reconciled: bool) -> tuple[str, list[object]]:
    clauses: list[str] = []
    args: list[object] = []
    if cutoff_utc is not None:
        clauses.append("timestamp_utc < ?")
        args.append(cutoff_utc)
    if only_reconciled:
        clauses.append("quality = 'reconciled'")
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", args


def _group_sqlite_by_month(
    con: sqlite3.Connection, table: str, aggs_sql: str,
    where_sql: str = "", args: Sequence[object] = (), *, order_by: bool = False,
) -> list[tuple[Any, ...]]:
    order = " ORDER BY source, y, m" if order_by else ""
    return con.execute(
        f"SELECT source, CAST(strftime('%Y', timestamp_utc, 'unixepoch') AS INTEGER) AS y, "
        f"CAST(strftime('%m', timestamp_utc, 'unixepoch') AS INTEGER) AS m, {aggs_sql} "
        f"FROM {table} {where_sql} GROUP BY source, y, m{order}",
        args,
    ).fetchall()


def _list_sqlite_partitions(
    db_path: pathlib.Path, table: str, where_sql: str, args: Sequence[object]
) -> list[tuple[str, int, int, int]]:
    with sqlite3.connect(db_path, timeout=30.0) as con:
        rows = _group_sqlite_by_month(con, table, "COUNT(*)", where_sql, args, order_by=True)
    return [(validate_source_id(str(r[0])), int(r[1]), int(r[2]), int(r[3])) for r in rows]


def _compact_partition_from_sqlite(
    db_path: pathlib.Path, target: pathlib.Path, spec: _DatasetCompactSpec,
    where_part: str, params: Sequence[object], *, memory_limit_mb: int, threads: int,
) -> None:
    """Stream one `(source, year, month)` slice from SQLite straight to zstd Parquet."""
    incoming = f"SELECT {spec.sqlite_select_sql}, 1 AS _prio FROM state_db.{spec.table} {where_part}"
    _merge_into_parquet_atomic(
        target, incoming, spec.columns, dedupe_cols=spec.dedupe_cols, order_cols=spec.order_cols,
        memory_limit_mb=memory_limit_mb, threads=threads, attach_db_path=db_path, params=params,
    )


def _reclaim_sqlite_space(db_path: pathlib.Path) -> None:
    with sqlite3.connect(db_path, timeout=30.0) as con:
        con.execute("PRAGMA incremental_vacuum")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _parse_partition_key(path: pathlib.Path) -> tuple[str, int, int] | None:
    try:
        month_dir, year_dir, source_dir = path.parent.name, path.parent.parent.name, path.parent.parent.parent.name
        if not (source_dir.startswith("source=") and year_dir.startswith("year=") and month_dir.startswith("month=")):
            return None
        return validate_source_id(source_dir[7:]), int(year_dir[5:]), int(month_dir[6:])
    except ValueError:
        return None


def _parquet_list_sql(paths: Sequence[pathlib.Path]) -> str:
    return "[" + ", ".join(f"'{_qpath(p)}'" for p in paths) + "]"


def _sqlite_scope_predicates(
    source: str | None, start_utc: int | None, end_utc: int | None, *, inline_literals: bool = False
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    for col, op, val, is_str in (
        ("source", "=", source, True), ("timestamp_utc", ">=", start_utc, False), ("timestamp_utc", "<", end_utc, False)
    ):
        if val is None:
            continue
        if inline_literals:
            lit = f"'{_qpath(str(val))}'" if is_str else str(val)
            clauses.append(f"{col} {op} {lit}")
        else:
            clauses.append(f"{col} {op} ?")
            params.append(val)
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _list_distinct_sqlite_sources(con: sqlite3.Connection, table: str) -> list[str]:
    # Recursive skip-scan walks distinct leading `source` keys via covering index in O(S * log N).
    rows = con.execute(
        f"WITH RECURSIVE srcs(s) AS ("
        f"SELECT MIN(source) FROM {table} "
        f"UNION ALL "
        f"SELECT (SELECT MIN(source) FROM {table} WHERE source > srcs.s) "
        f"FROM srcs WHERE srcs.s IS NOT NULL"
        f") SELECT s FROM srcs WHERE s IS NOT NULL"
    ).fetchall()
    return [str(r[0]) for r in rows]


def _seek_ts_bound(
    con: sqlite3.Connection, table: str, source: str, *,
    lower_inc: int | None, upper_exc: int | None, descending: bool,
) -> int | None:
    where_sql, params = _sqlite_scope_predicates(source, lower_inc, upper_exc)
    direction = "DESC" if descending else "ASC"
    row = con.execute(
        f"SELECT timestamp_utc FROM {table} {where_sql} ORDER BY timestamp_utc {direction} LIMIT 1",
        params,
    ).fetchone()
    return None if row is None else int(row[0])


def _table_live_ranges(
    con: sqlite3.Connection, table: str, *,
    source: str | None = None, start_utc: int | None = None, end_utc: int | None = None,
) -> dict[tuple[str, int, int], tuple[int, int]]:
    """Return `(source, year, month) -> (min_ts, max_ts)` using O(log N) covering-index seeks."""
    if start_utc is not None and end_utc is not None and start_utc >= end_utc:
        return {}
    sources = [source] if source is not None else _list_distinct_sqlite_sources(con, table)
    ranges: dict[tuple[str, int, int], tuple[int, int]] = {}
    for src in sources:
        cursor = start_utc
        while True:
            first_ts = _seek_ts_bound(con, table, src, lower_inc=cursor, upper_exc=end_utc, descending=False)
            if first_ts is None:
                break
            dt = datetime.fromtimestamp(first_ts, tz=timezone.utc)
            _, m_end = _month_bounds_utc(dt.year, dt.month)
            upper = m_end if end_utc is None else min(m_end, end_utc)
            last_ts = _seek_ts_bound(con, table, src, lower_inc=first_ts, upper_exc=upper, descending=True)
            assert last_ts is not None
            ranges[(validate_source_id(src), dt.year, dt.month)] = (first_ts, last_ts)
            if end_utc is not None and upper >= end_utc:
                break
            cursor = upper
    return ranges


def _partition_overlaps_window(
    key: tuple[str, int, int], source: str | None, start_utc: int | None, end_utc: int | None
) -> bool:
    if source is not None and key[0] != source:
        return False
    if start_utc is None and end_utc is None:
        return True
    m_start, m_end = _month_bounds_utc(key[1], key[2])
    return (end_utc is None or m_start < end_utc) and (start_utc is None or m_end > start_utc)


def _filter_parquet_files(
    files: Sequence[pathlib.Path], *, source: str | None, start_utc: int | None, end_utc: int | None
) -> list[pathlib.Path]:
    if start_utc is not None and end_utc is not None and start_utc >= end_utc:
        return []
    return [p for p in files if (k := _parse_partition_key(p)) is None or _partition_overlaps_window(k, source, start_utc, end_utc)]


def _sqlite_scope_where(source: str | None, start_utc: int | None, end_utc: int | None) -> str:
    return _sqlite_scope_predicates(source, start_utc, end_utc, inline_literals=True)[0]


def _inspect_sqlite_live_ranges(
    db_path: pathlib.Path, *,
    source: str | None = None, start_utc: int | None = None, end_utc: int | None = None,
    include_covariates: bool = True,
) -> tuple[dict[tuple[str, int, int], tuple[int, int]], dict[tuple[str, int, int], tuple[int, int]]]:
    if start_utc is not None and end_utc is not None and start_utc >= end_utc:
        return {}, {}
    with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
        obs_live = _table_live_ranges(con, "live_observations", source=source, start_utc=start_utc, end_utc=end_utc)
        cov_live = (
            _table_live_ranges(con, "live_covariates", source=source, start_utc=start_utc, end_utc=end_utc)
            if include_covariates else {}
        )
    return obs_live, cov_live


@dataclass(frozen=True)
class _ParquetFooterStats:
    non_missing_count: int | None
    has_missing: bool
    ts_min: int | None
    ts_max: int | None


@dataclass(frozen=True)
class _OverlapSlice:
    source: str
    path: pathlib.Path
    ov_lo: int
    ov_hi: int
    pq_has_outside: bool


def _read_parquet_footer_stats(
    con: duckdb.DuckDBPyConnection, paths: Sequence[pathlib.Path]
) -> dict[pathlib.Path, _ParquetFooterStats]:
    """Read `load_kw` null stats and `timestamp_utc` min/max bounds in one `parquet_metadata()` pass."""
    if not paths:
        return {}
    by_str = {str(p): p for p in paths}
    rows = con.execute(
        f"SELECT file_name, path_in_schema, SUM(row_group_num_rows), SUM(stats_null_count), "
        f"COUNT(*) FILTER (WHERE stats_null_count IS NULL), "
        f"MIN(CASE WHEN path_in_schema = 'timestamp_utc' THEN TRY_CAST(stats_min_value AS BIGINT) END), "
        f"MAX(CASE WHEN path_in_schema = 'timestamp_utc' THEN TRY_CAST(stats_max_value AS BIGINT) END), "
        f"COUNT(*) FILTER (WHERE path_in_schema = 'timestamp_utc' "
        f"AND (stats_min_value IS NULL OR stats_max_value IS NULL)) "
        f"FROM parquet_metadata({_parquet_list_sql(paths)}) "
        f"WHERE path_in_schema IN ('load_kw', 'timestamp_utc') GROUP BY file_name, path_in_schema"
    ).fetchall()
    load_meta: dict[pathlib.Path, tuple[int | None, bool]] = {}
    ts_meta: dict[pathlib.Path, tuple[int | None, int | None]] = {}
    for fname, col, n_rows, n_null, miss_null, ts_lo, ts_hi, miss_ts in rows:
        p = by_str.get(str(fname))
        if p is None:
            continue
        if col == "load_kw" and int(miss_null) == 0 and n_rows is not None and n_null is not None:
            load_meta[p] = (int(n_rows) - int(n_null), int(n_null) > 0)
        elif col == "timestamp_utc" and int(miss_ts) == 0 and ts_lo is not None and ts_hi is not None:
            ts_meta[p] = (int(ts_lo), int(ts_hi))
    return {
        p: _ParquetFooterStats(*load_meta.get(p, (None, True)), *ts_meta.get(p, (None, None)))
        for p in paths
    }


def _split_same_month_slice(
    src: str, key: tuple[str, int, int], path: pathlib.Path,
    live: tuple[int, int], st: _ParquetFooterStats,
) -> tuple[bool, list[tuple[int, int]], _OverlapSlice | None]:
    live_min, live_max = live
    if st.ts_min is None or st.ts_max is None:
        m_start, m_end = _month_bounds_utc(key[1], key[2])
        return False, [], _OverlapSlice(src, path, m_start, m_end - 1, False)
    if st.ts_max < live_min or st.ts_min > live_max:
        return True, [(live_min, live_max)], None
    ov_lo, ov_hi = max(st.ts_min, live_min), min(st.ts_max, live_max)
    disj: list[tuple[int, int]] = []
    if live_min < ov_lo:
        disj.append((live_min, ov_lo - 1))
    if live_max > ov_hi:
        disj.append((ov_hi + 1, live_max))
    return False, disj, _OverlapSlice(src, path, ov_lo, ov_hi, st.ts_min < ov_lo or st.ts_max > ov_hi)


def _classify_source_slices(
    src: str,
    files: Sequence[tuple[tuple[str, int, int], pathlib.Path]],
    live_ranges: dict[tuple[str, int, int], tuple[int, int]],
    footer_stats: dict[pathlib.Path, _ParquetFooterStats],
) -> tuple[list[pathlib.Path], list[tuple[int, int]], list[_OverlapSlice]]:
    clean: list[pathlib.Path] = []
    disjoint_live: list[tuple[int, int]] = []
    overlaps: list[_OverlapSlice] = []
    pq_keys: set[tuple[str, int, int]] = set()
    for key, path in sorted(files):
        pq_keys.add(key)
        live = live_ranges.get(key)
        if live is None:
            clean.append(path)
            continue
        is_clean, disj, ov = _split_same_month_slice(src, key, path, live, footer_stats[path])
        if is_clean:
            clean.append(path)
        disjoint_live.extend(disj)
        if ov is not None:
            overlaps.append(ov)
    disjoint_live.extend(b for k, b in sorted(live_ranges.items()) if k[0] == src and k not in pq_keys)
    return clean, disjoint_live, overlaps


def _accumulate_clean_parquet(
    con: duckdb.DuckDBPyConnection,
    clean_files: Sequence[pathlib.Path],
    footer_stats: dict[pathlib.Path, _ParquetFooterStats],
) -> tuple[tuple[int | None, int | None], int]:
    """Sum clean Parquet non-missing counts and compute edge-file bounds, skipping scans when footer is exact."""
    total = 0
    non_empty: list[pathlib.Path] = []
    for path in clean_files:
        cnt = footer_stats[path].non_missing_count
        if cnt is None:
            row = con.execute(f"SELECT COUNT(*) FROM read_parquet('{_qpath(path)}') WHERE NOT is_missing").fetchone()
            cnt = 0 if row is None else int(row[0])
        total += cnt
        if cnt > 0:
            non_empty.append(path)
    bounds: tuple[int | None, int | None] = (None, None)
    for edge in ({non_empty[0], non_empty[-1]} if non_empty else ()):
        st = footer_stats[edge]
        # When `load_kw` has zero nulls, every row is non-missing so footer timestamp bounds are exact.
        if not st.has_missing and st.ts_min is not None and st.ts_max is not None:
            bounds = _merge_bounds(bounds, st.ts_min, st.ts_max)
            continue
        row = con.execute(
            f"SELECT MIN(timestamp_utc), MAX(timestamp_utc) FROM read_parquet('{_qpath(edge)}') WHERE NOT is_missing"
        ).fetchone()
        if row is not None:
            bounds = _merge_bounds(bounds, None if row[0] is None else int(row[0]), None if row[1] is None else int(row[1]))
    return bounds, total


def _query_sqlite_disjoint_non_missing(
    db_path: pathlib.Path,
    disjoint_by_src: dict[str, list[tuple[int, int]]],
    overlapping_srcs: set[str],
) -> dict[str, tuple[int, int, int]]:
    """Query SQLite non-missing bounds/counts for non-overlapping slices via sequential PK scan."""
    active = {src: ivs for src, ivs in disjoint_by_src.items() if ivs}
    if not active or not db_path.is_file():
        return {}
    out: dict[str, tuple[int, int, int]] = {}
    with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
        for src, intervals in active.items():
            # Why `+timestamp_utc`: prevents SQLite from picking `idx_live_obs_source_ts` and doing
            # slow per-row secondary-index random lookups back into the WITHOUT ROWID primary key.
            if src not in overlapping_srcs:
                sql = "SELECT MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) FROM live_observations WHERE source = ? AND is_missing = 0"
                params: list[object] = [src]
            else:
                iv_sql = " OR ".join("(+timestamp_utc >= ? AND +timestamp_utc <= ?)" for _ in intervals)
                sql = f"SELECT MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) FROM live_observations WHERE source = ? AND is_missing = 0 AND ({iv_sql})"
                params = [src, *(ts for lo, hi in intervals for ts in (lo, hi))]
            row = con.execute(sql, params).fetchone()
            if row is not None and int(row[2]) > 0:
                out[src] = (int(row[0]), int(row[1]), int(row[2]))
    return out


def _merge_agg_row(
    bounds: tuple[int | None, int | None], total: int, row: tuple[Any, ...] | None
) -> tuple[tuple[int | None, int | None], int]:
    if row is None or int(row[2]) <= 0:
        return bounds, total
    return _merge_bounds(bounds, int(row[0]), int(row[1])), total + int(row[2])


def _accumulate_overlap_slice(
    con: duckdb.DuckDBPyConnection,
    sl: _OverlapSlice,
    bounds: tuple[int | None, int | None],
    total: int,
) -> tuple[tuple[int | None, int | None], int]:
    """Deduplicate one true Parquet+SQLite intersection slice on the shared attached DuckDB connection."""
    q, src_q = _qpath(sl.path), _qpath(sl.source)
    if sl.pq_has_outside:
        out_row = con.execute(
            f"SELECT MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) FROM read_parquet('{q}') "
            f"WHERE NOT is_missing AND (timestamp_utc < {sl.ov_lo} OR timestamp_utc > {sl.ov_hi})"
        ).fetchone()
        bounds, total = _merge_agg_row(bounds, total, out_row)
    ov_row = con.execute(
        f"SELECT MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) FROM ("
        f"SELECT timestamp_utc, is_missing FROM ("
        f"SELECT timestamp_utc, entity_id, is_missing, quality, 0 AS _layer FROM read_parquet('{q}') "
        f"WHERE timestamp_utc >= {sl.ov_lo} AND timestamp_utc <= {sl.ov_hi} UNION ALL "
        f"SELECT timestamp_utc, entity_id, (is_missing != 0) AS is_missing, quality, 1 AS _layer "
        f"FROM state_db.live_observations WHERE source = '{src_q}' "
        f"AND timestamp_utc >= {sl.ov_lo} AND timestamp_utc <= {sl.ov_hi}"
        f") QUALIFY row_number() OVER (PARTITION BY entity_id, timestamp_utc "
        f"ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _layer DESC) = 1"
        f") WHERE NOT is_missing"
    ).fetchone()
    return _merge_agg_row(bounds, total, ov_row)


def _read_sqlite_freshness_inputs(
    db_path: pathlib.Path,
) -> tuple[dict[str, int], dict[tuple[str, int, int], tuple[int, int]], dict[tuple[str, int, int], tuple[int, int, int]]]:
    if not db_path.is_file():
        return {}, {}, {}
    _verify_sqlite_v2(db_path)
    with contextlib.closing(sqlite3.connect(db_path, timeout=30.0)) as con:
        ent_counts = {str(r[0]): int(r[1]) for r in con.execute("SELECT source, COUNT(entity_id) FROM entities GROUP BY source").fetchall()}
        live_ranges = _table_live_ranges(con, "live_observations")
        nm_rows = _group_sqlite_by_month(
            con, "live_observations", "MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*)", "WHERE is_missing = 0",
        )
    live_nm = {(validate_source_id(str(r[0])), int(r[1]), int(r[2])): (int(r[3]), int(r[4]), int(r[5])) for r in nm_rows}
    return ent_counts, live_ranges, live_nm


def _clean_parquet_counts(con: duckdb.DuckDBPyConnection, paths: Sequence[pathlib.Path]) -> dict[pathlib.Path, int]:
    if not paths:
        return {}
    by_str = {str(p): p for p in paths}
    rows = con.execute(
        f"SELECT file_name, SUM(row_group_num_rows - stats_null_count), COUNT(*) FILTER (WHERE stats_null_count IS NULL) "
        f"FROM parquet_metadata({_parquet_list_sql(paths)}) WHERE path_in_schema = 'load_kw' GROUP BY file_name"
    ).fetchall()
    counts: dict[pathlib.Path, int] = {}
    for fname, cnt, missing_stats in rows:
        p = by_str.get(str(fname))
        if p is not None and int(missing_stats) == 0 and cnt is not None:
            counts[p] = int(cnt)
    for p in paths:
        if p not in counts:
            row = con.execute(f"SELECT COUNT(*) FROM read_parquet('{_qpath(p)}') WHERE NOT is_missing").fetchone()
            counts[p] = 0 if row is None else int(row[0])
    return counts


def _merge_bounds(
    cur: tuple[int | None, int | None], lo: int | None, hi: int | None
) -> tuple[int | None, int | None]:
    e, l = cur
    return (lo if e is None else (e if lo is None else min(e, lo))), (hi if l is None else (l if hi is None else max(l, hi)))


def _dedupe_view_sql(parts: list[str], cols: str, partition_cols: str, empty_sql: str) -> str:
    if not parts:
        return empty_sql
    union_sql = " UNION ALL ".join(parts)
    # Wrap QUALIFY in a subquery so it composes unambiguously inside an outer UNION ALL.
    return (
        f"SELECT {cols} FROM (SELECT {cols} FROM ({union_sql}) "
        f"QUALIFY row_number() OVER (PARTITION BY {partition_cols} "
        "ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _layer DESC) = 1)"
    )


def _split_parquet_by_live(
    parquet_files: Sequence[pathlib.Path], live_ranges: dict[tuple[str, int, int], tuple[int, int]]
) -> tuple[list[pathlib.Path], list[tuple[tuple[str, int, int], pathlib.Path, int, int]], list[pathlib.Path]]:
    clean: list[pathlib.Path] = []
    overlap: list[tuple[tuple[str, int, int], pathlib.Path, int, int]] = []
    unknown: list[pathlib.Path] = []
    for path in parquet_files:
        key = _parse_partition_key(path)
        if key is None:
            unknown.append(path)
        elif key in live_ranges:
            min_ts, max_ts = live_ranges[key]
            overlap.append((key, path, min_ts, max_ts))
        else:
            clean.append(path)
    return clean, overlap, unknown


def _append_live_branches(
    spec: _UnifiedViewSpec,
    overlap_keys: set[tuple[str, int, int]],
    has_unknown: bool,
    live_ranges: dict[tuple[str, int, int], tuple[int, int]],
    branches: list[str],
    dedupe_parts: list[str],
    sqlite_where: str = "",
) -> None:
    if has_unknown or overlap_keys == set(live_ranges):
        dedupe_parts.append(f"SELECT {spec.sqlite_select}, 1 AS _layer FROM state_db.{spec.sqlite_table} {sqlite_where}")
        return
    for key, (min_ts, max_ts) in sorted(live_ranges.items()):
        where = f"WHERE source = '{key[0]}' AND timestamp_utc >= {min_ts} AND timestamp_utc <= {max_ts}"
        if key in overlap_keys:
            dedupe_parts.append(f"SELECT {spec.sqlite_select}, 1 AS _layer FROM state_db.{spec.sqlite_table} {where}")
        else:
            branches.append(f"SELECT {spec.sqlite_select} FROM state_db.{spec.sqlite_table} {where}")


def _append_parquet_overlap_branches(
    spec: _UnifiedViewSpec,
    clean_files: Sequence[pathlib.Path],
    overlap: Sequence[tuple[tuple[str, int, int], pathlib.Path, int, int]],
    unknown_files: Sequence[pathlib.Path],
    branches: list[str],
    dedupe_parts: list[str],
) -> None:
    if clean_files:
        branches.append(
            f"SELECT {spec.parquet_select} FROM read_parquet({_parquet_list_sql(clean_files)}, hive_partitioning=true)"
        )
    for _, path, min_ts, max_ts in overlap:
        q = _qpath(path)
        branches.append(
            f"SELECT {spec.parquet_select} FROM read_parquet('{q}', hive_partitioning=true) "
            f"WHERE timestamp_utc < {min_ts} OR timestamp_utc > {max_ts}"
        )
        dedupe_parts.append(
            f"SELECT {spec.parquet_select}, 0 AS _layer FROM read_parquet('{q}', hive_partitioning=true) "
            f"WHERE timestamp_utc >= {min_ts} AND timestamp_utc <= {max_ts}"
        )
    if unknown_files:
        dedupe_parts.append(
            f"SELECT {spec.parquet_select}, 0 AS _layer "
            f"FROM read_parquet({_parquet_list_sql(unknown_files)}, hive_partitioning=true)"
        )


def _build_overlap_branches(
    spec: _UnifiedViewSpec,
    clean_files: Sequence[pathlib.Path],
    overlap: Sequence[tuple[tuple[str, int, int], pathlib.Path, int, int]],
    unknown_files: Sequence[pathlib.Path],
    live_ranges: dict[tuple[str, int, int], tuple[int, int]],
    sqlite_where: str = "",
) -> str:
    branches: list[str] = []
    dedupe_parts: list[str] = []
    _append_parquet_overlap_branches(spec, clean_files, overlap, unknown_files, branches, dedupe_parts)
    _append_live_branches(
        spec, {key for key, _, _, _ in overlap}, bool(unknown_files), live_ranges, branches, dedupe_parts, sqlite_where
    )
    branches.append(_dedupe_view_sql(dedupe_parts, spec.out_cols, spec.partition_cols, spec.empty_sql))
    return " UNION ALL ".join(branches)


def _build_unified_view_sql(
    spec: _UnifiedViewSpec,
    parquet_files: Sequence[pathlib.Path],
    live_ranges: dict[tuple[str, int, int], tuple[int, int]],
    *, sqlite_where: str = "",
) -> str:
    """Build a unified Parquet + SQLite view that only deduplicates overlapping slices."""
    # Parquet monthly partitions and SQLite PKs are each internally unique, so non-overlapping
    # slices stream without a full-dataset WINDOW operator (avoiding OOM on multi-year stores).
    if not parquet_files and not live_ranges:
        return spec.empty_sql
    if not parquet_files:
        return f"SELECT {spec.sqlite_select} FROM state_db.{spec.sqlite_table} {sqlite_where}"
    if not live_ranges:
        return f"SELECT {spec.parquet_select} FROM read_parquet({_parquet_list_sql(parquet_files)}, hive_partitioning=true)"
    clean_files, overlap, unknown_files = _split_parquet_by_live(parquet_files, live_ranges)
    if not overlap and not unknown_files:
        return (
            f"SELECT {spec.parquet_select} FROM read_parquet({_parquet_list_sql(clean_files)}, hive_partitioning=true) "
            f"UNION ALL SELECT {spec.sqlite_select} FROM state_db.{spec.sqlite_table} {sqlite_where}"
        )
    return _build_overlap_branches(spec, clean_files, overlap, unknown_files, live_ranges, sqlite_where)


class ParquetBackfillWriter:
    """Disk-backed monthly staging writer that flushes directly to zstd Parquet."""

    def __init__(self, store: DuckDbParquetStore) -> None:
        self._store = store
        self._month = _MonthLookup()
        parquet_root = store.data_dir / "parquet"
        parquet_root.mkdir(parents=True, exist_ok=True)
        # Keep staging on the data disk rather than /tmp (which may be a small tmpfs).
        self._tmp_dir = tempfile.TemporaryDirectory(prefix=".backfill_stage_", dir=parquet_root)
        self._stage_root = pathlib.Path(self._tmp_dir.name)
        self._obs_files: dict[tuple[str, int, int], tuple[pathlib.Path, int]] = {}
        self._cov_files: dict[tuple[str, int, int], tuple[pathlib.Path, int]] = {}

    @property
    def staged_rows(self) -> int:
        return sum(c for _, c in self._obs_files.values()) + sum(c for _, c in self._cov_files.values())

    @property
    def staged_months(self) -> frozenset[tuple[str, int, int]]:
        return frozenset(self._obs_files.keys() | self._cov_files.keys())

    def _append_grouped(
        self, prefix: str, files: dict[tuple[str, int, int], tuple[pathlib.Path, int]],
        grouped: dict[tuple[str, int, int], list[tuple[object, ...]]],
    ) -> None:
        for (source, year, month), batch in grouped.items():
            key = (validate_source_id(source), year, month)
            csv_path = self._stage_root / f"{prefix}_{key[0]}_{year:04d}_{month:02d}.csv"
            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(batch)
            prev = files[key][1] if key in files else 0
            files[key] = (csv_path, prev + len(batch))

    def stage_batch(
        self, observations: Iterable[Observation], covariates: Iterable[Covariate] = ()
    ) -> frozenset[tuple[str, int, int]]:
        """Append one batch's rows to per-month temp CSVs; return touched `(source, y, m)` keys."""
        obs_grouped: dict[tuple[str, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for o in observations:
            y, m = self._month.resolve(o.timestamp_utc)
            obs_grouped[(o.source, y, m)].append((o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, o.quality.value))
        cov_grouped: dict[tuple[str, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for c in covariates:
            y, m = self._month.resolve(c.timestamp_utc)
            cov_grouped[(c.source, y, m)].append((c.timestamp_utc, c.entity_id, c.name, c.value, c.quality.value))
        self._append_grouped("obs", self._obs_files, obs_grouped)
        self._append_grouped("cov", self._cov_files, cov_grouped)
        return frozenset(obs_grouped.keys() | cov_grouped.keys())

    def _flush_dataset_month(
        self, spec: _DatasetCompactSpec,
        files: dict[tuple[str, int, int], tuple[pathlib.Path, int]], key: tuple[str, int, int],
    ) -> bool:
        entry = files.get(key)
        if entry is None:
            return False
        csv_path, _ = entry
        source, year, month = key
        _merge_csv_into_parquet(
            csv_path, self._store.partition_path(spec.dataset, source, year, month), spec.columns,
            dedupe_cols=spec.dedupe_cols, order_cols=spec.order_cols,
            memory_limit_mb=self._store._memory_limit_mb, threads=self._store._threads,
        )
        files.pop(key)
        csv_path.unlink(missing_ok=True)
        return True

    def flush_months(self, months: Iterable[tuple[str, int, int]]) -> int:
        """Atomically write staged CSVs for `months` to zstd Parquet and delete temp files."""
        flushed = 0
        for key in sorted(set(months)):
            obs_ok = self._flush_dataset_month(_OBS_COMPACT_SPEC, self._obs_files, key)
            cov_ok = self._flush_dataset_month(_COV_COMPACT_SPEC, self._cov_files, key)
            if obs_ok or cov_ok:
                flushed += 1
        return flushed

    def flush_all(self) -> int:
        return self.flush_months(self.staged_months)

    def close(self) -> None:
        self._tmp_dir.cleanup()

    def __enter__(self) -> ParquetBackfillWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class DuckDbParquetStore:
    """Manages Hive-partitioned Parquet files and unified DuckDB analytical views."""

    def __init__(
        self,
        data_dir: pathlib.Path | str,
        *,
        memory_limit_mb: int = DEFAULT_DUCKDB_MEMORY_LIMIT_MB,
        threads: int = DEFAULT_DUCKDB_THREADS,
    ) -> None:
        self._memory_limit_mb, self._threads = _validate_duckdb_limits(memory_limit_mb, threads)
        self.data_dir = pathlib.Path(data_dir)
        self.state_db_path = self.data_dir / "state.sqlite"
        self.observations_dir = self.data_dir / "parquet" / "observations"
        self.covariates_dir = self.data_dir / "parquet" / "covariates"
        self._verified_cov_lock = threading.Lock()
        self._verified_cov_schemas: dict[pathlib.Path, tuple[int, int]] = {}
        self._ro_sqlite_lock = threading.Lock()
        self._ro_sqlite = _StagedSqliteCache()
        self._ro_sqlite_finalizer = weakref.finalize(self, _cleanup_staged_sqlite, self._ro_sqlite)

    @property
    def memory_limit_mb(self) -> int:
        return self._memory_limit_mb

    @property
    def threads(self) -> int:
        return self._threads

    @property
    def verified_covariate_paths(self) -> frozenset[pathlib.Path]:
        """Return an immutable snapshot of covariate Parquet paths currently verified in cache."""
        with self._verified_cov_lock:
            return frozenset(self._verified_cov_schemas)

    @property
    def staged_sqlite_path(self) -> pathlib.Path | None:
        """Return the active private staged SQLite copy for a read-only store, or `None`."""
        with self._ro_sqlite_lock:
            return self._ro_sqlite.staged_path

    def close(self) -> None:
        """Clean up any private temporary directory staged for read-only SQLite reads."""
        with self._ro_sqlite_lock:
            old = self._ro_sqlite.clear()
        if old is not None:
            old.cleanup()

    def _resolve_readable_sqlite_path(self) -> pathlib.Path:
        """Return a WAL-readable SQLite path (direct when writable, else cached private staged copy)."""
        if not self.state_db_path.is_file() or _is_writable_sqlite_store(self.data_dir, self.state_db_path):
            return self.state_db_path
        with self._ro_sqlite_lock:
            fp = _sqlite_read_fingerprint(self.state_db_path)
            if self._ro_sqlite.matches(fp) and self._ro_sqlite.staged_path is not None:
                return self._ro_sqlite.staged_path
            staged_fp, tmp_dir, staged_path = _stage_readable_sqlite_with_retry(self.state_db_path)
            old = self._ro_sqlite.replace(staged_fp, tmp_dir, staged_path)
        if old is not None:
            old.cleanup()
        return staged_path

    def partition_path(self, dataset: str, source: str, year: int, month: int) -> pathlib.Path:
        src = validate_source_id(source)
        root = self.observations_dir if dataset == "observations" else self.covariates_dir
        return root / f"source={src}" / f"year={year:04d}" / f"month={month:02d}" / "part.parquet"

    def _write_grouped(
        self, dataset: str, columns: Sequence[tuple[str, str]],
        grouped: dict[tuple[str, int, int], list[tuple[object, ...]]], *, dedupe_cols: str, order_cols: str,
    ) -> int:
        written = 0
        for (source, year, month), batch in sorted(grouped.items()):
            _write_partition_atomic(
                self.partition_path(dataset, source, year, month),
                columns, batch, dedupe_cols=dedupe_cols, order_cols=order_cols,
                memory_limit_mb=self._memory_limit_mb, threads=self._threads,
            )
            written += len(batch)
        return written

    def open_backfill_writer(self) -> ParquetBackfillWriter:
        """Open a disk-backed writer that flushes monthly backfill partitions straight to Parquet."""
        return ParquetBackfillWriter(self)

    def write_observations(self, rows: Iterable[Observation]) -> int:
        months = _MonthLookup()
        grouped: dict[tuple[str, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for o in rows:
            y, m = months.resolve(o.timestamp_utc)
            grouped[(o.source, y, m)].append((o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, o.quality.value))
        return self._write_grouped(
            "observations", _OBS_COLS, grouped,
            dedupe_cols="entity_id, timestamp_utc", order_cols="entity_id, timestamp_utc",
        )

    def write_covariates(self, rows: Iterable[Covariate]) -> int:
        months = _MonthLookup()
        grouped: dict[tuple[str, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for c in rows:
            y, m = months.resolve(c.timestamp_utc)
            grouped[(c.source, y, m)].append((c.timestamp_utc, c.entity_id, c.name, c.value, c.quality.value))
        return self._write_grouped(
            "covariates", _COV_COLS, grouped,
            dedupe_cols="entity_id, timestamp_utc, name", order_cols="name, entity_id, timestamp_utc",
        )

    def _compact_dataset_from_sqlite(
        self, spec: _DatasetCompactSpec, where_sql: str, args: Sequence[object],
        *, cutoff_utc: int | None, only_reconciled: bool, prune_sqlite: bool,
    ) -> tuple[int, set[tuple[str, int, int]]]:
        parts = _list_sqlite_partitions(self.state_db_path, spec.table, where_sql, args)
        qual_sql = " AND quality = 'reconciled'" if only_reconciled else ""
        where_part = f"WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ?{qual_sql}"
        total = 0
        touched: set[tuple[str, int, int]] = set()
        for source, year, month, row_count in parts:
            m_start, m_end = _month_bounds_utc(year, month)
            eff_end = m_end if cutoff_utc is None else min(m_end, cutoff_utc)
            if m_start >= eff_end:
                continue
            params: list[object] = [source, m_start, eff_end]
            _compact_partition_from_sqlite(
                self.state_db_path, self.partition_path(spec.dataset, source, year, month), spec,
                where_part, params, memory_limit_mb=self._memory_limit_mb, threads=self._threads,
            )
            if prune_sqlite:
                with sqlite3.connect(self.state_db_path, timeout=30.0) as scon:
                    scon.execute(f"DELETE FROM {spec.table} {where_part}", params)
            total += row_count
            touched.add((source, year, month))
        return total, touched

    def compact_from_sqlite(
        self, *, cutoff_utc: int | None = None, only_reconciled: bool = False, prune_sqlite: bool = True
    ) -> CompactionSummary:
        """Stream eligible rows from `state.sqlite` partition-by-partition into monthly Parquet."""
        if not self.state_db_path.is_file():
            return CompactionSummary(0, 0, 0)
        _verify_sqlite_v2(self.state_db_path)
        where_sql, args = _sqlite_filter_clause(cutoff_utc, only_reconciled)
        obs_count, obs_parts = self._compact_dataset_from_sqlite(
            _OBS_COMPACT_SPEC, where_sql, args,
            cutoff_utc=cutoff_utc, only_reconciled=only_reconciled, prune_sqlite=prune_sqlite,
        )
        cov_count, cov_parts = self._compact_dataset_from_sqlite(
            _COV_COMPACT_SPEC, where_sql, args,
            cutoff_utc=cutoff_utc, only_reconciled=only_reconciled, prune_sqlite=prune_sqlite,
        )
        if prune_sqlite and (obs_count or cov_count):
            _reclaim_sqlite_space(self.state_db_path)
        return CompactionSummary(obs_count, cov_count, len(obs_parts | cov_parts))

    def _glob_partitions(self, root: pathlib.Path, source: str | None) -> list[pathlib.Path]:
        pattern = f"source={source}/year=*/month=*/part.parquet" if source is not None else "source=*/year=*/month=*/part.parquet"
        return sorted(root.glob(pattern))

    def _list_verified_cov_files(
        self, con: duckdb.DuckDBPyConnection, *, source: str | None, start_utc: int | None, end_utc: int | None
    ) -> list[pathlib.Path]:
        cov_files = _filter_parquet_files(
            self._glob_partitions(self.covariates_dir, source), source=source, start_utc=start_utc, end_utc=end_utc
        )
        for path in cov_files:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
            with self._verified_cov_lock:
                if self._verified_cov_schemas.get(path) == sig:
                    continue
            _verify_parquet_schema(con, str(path), _COV_COL_NAMES)
            with self._verified_cov_lock:
                self._verified_cov_schemas[path] = sig
        return cov_files

    def _attach_state_views(
        self, con: duckdb.DuckDBPyConnection, *, attach_sqlite: bool, include_dimensions: bool,
        sqlite_path: pathlib.Path,
    ) -> None:
        if attach_sqlite:
            con.execute(f"ATTACH '{_qpath(sqlite_path)}' AS state_db (TYPE SQLITE, READ_ONLY)")
        if attach_sqlite and include_dimensions:
            con.execute("CREATE VIEW v_entities AS SELECT * FROM state_db.entities")
            con.execute("CREATE VIEW v_entity_hierarchy AS SELECT * FROM state_db.entity_hierarchy")
        else:
            con.execute(f"CREATE VIEW v_entities AS {_EMPTY_ENTITIES_SQL}")
            con.execute(f"CREATE VIEW v_entity_hierarchy AS {_EMPTY_HIER_SQL}")

    def _build_cov_view_sql(
        self, con: duckdb.DuckDBPyConnection, cov_live: dict[tuple[str, int, int], tuple[int, int]],
        *, source: str | None, start_utc: int | None, end_utc: int | None, include_covariates: bool, sqlite_where: str,
    ) -> str:
        if not include_covariates:
            return _EMPTY_COV_SQL
        cov_files = self._list_verified_cov_files(con, source=source, start_utc=start_utc, end_utc=end_utc)
        return _build_unified_view_sql(_COV_VIEW_SPEC, cov_files, cov_live, sqlite_where=sqlite_where)

    def _create_unified_views(
        self, con: duckdb.DuckDBPyConnection, *,
        source: str | None, start_utc: int | None, end_utc: int | None,
        obs_live: dict[tuple[str, int, int], tuple[int, int]],
        cov_live: dict[tuple[str, int, int], tuple[int, int]],
        attach_sqlite: bool, include_covariates: bool, include_dimensions: bool,
        sqlite_path: pathlib.Path,
    ) -> None:
        obs_files = _filter_parquet_files(
            self._glob_partitions(self.observations_dir, source), source=source, start_utc=start_utc, end_utc=end_utc
        )
        sqlite_where = _sqlite_scope_where(source, start_utc, end_utc)
        self._attach_state_views(
            con, attach_sqlite=attach_sqlite, include_dimensions=include_dimensions, sqlite_path=sqlite_path
        )
        obs_sql = _build_unified_view_sql(_OBS_VIEW_SPEC, obs_files, obs_live, sqlite_where=sqlite_where)
        con.execute(f"CREATE VIEW v_observations AS {obs_sql}")
        cov_sql = self._build_cov_view_sql(
            con, cov_live, source=source, start_utc=start_utc, end_utc=end_utc,
            include_covariates=include_covariates, sqlite_where=sqlite_where,
        )
        con.execute(f"CREATE VIEW v_covariates AS {cov_sql}")

    def open_query_connection(
        self, *, source: str | None = None, start_utc: int | None = None,
        end_utc: int | None = None, include_covariates: bool = True, include_dimensions: bool = True,
    ) -> ScopedDuckDbConnection:
        """Open an in-memory DuckDB connection exposing unified v2 Parquet + SQLite views."""
        src = None if source is None else validate_source_id(source)
        if start_utc is not None and end_utc is not None and start_utc > end_utc:
            raise ValueError(f"start_utc ({start_utc}) must be <= end_utc ({end_utc})")
        has_sqlite = self.state_db_path.is_file()
        sqlite_path = self._resolve_readable_sqlite_path() if has_sqlite else self.state_db_path
        obs_live: dict[tuple[str, int, int], tuple[int, int]] = {}
        cov_live: dict[tuple[str, int, int], tuple[int, int]] = {}
        if has_sqlite:
            _verify_sqlite_v2(sqlite_path)
            obs_live, cov_live = _inspect_sqlite_live_ranges(
                sqlite_path, source=src, start_utc=start_utc, end_utc=end_utc, include_covariates=include_covariates,
            )
        attach_sqlite = has_sqlite and (include_dimensions or bool(obs_live) or bool(cov_live))
        tmp_dir = _make_connection_temp_dir(self.data_dir, "query_")
        con = duckdb.connect(":memory:")
        try:
            _configure_duckdb(con, memory_limit_mb=self._memory_limit_mb, threads=self._threads, temp_dir=pathlib.Path(tmp_dir.name))
            self._create_unified_views(
                con, source=src, start_utc=start_utc, end_utc=end_utc, obs_live=obs_live, cov_live=cov_live,
                attach_sqlite=attach_sqlite, include_covariates=include_covariates,
                include_dimensions=include_dimensions, sqlite_path=sqlite_path,
            )
        except Exception:
            _close_scoped_connection(con, tmp_dir)
            raise
        return ScopedDuckDbConnection(con, tmp_dir)

    def fingerprint_observation_store(self) -> tuple[tuple[str, int, int], ...]:
        """Return a fast `(path, mtime_ns, size)` fingerprint of observation Parquet + SQLite files."""
        wal_path = self.data_dir / "state.sqlite-wal"
        candidates = [self.state_db_path, wal_path, *self._glob_partitions(self.observations_dir, None)]
        entries: list[tuple[str, int, int]] = []
        for path in candidates:
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            # SQLite creates a 0-byte `-wal` file while any reader is open and removes it on close;
            # an empty WAL contains zero frames and must not trigger spurious cache invalidations.
            if path == wal_path and st.st_size == 0:
                continue
            entries.append((str(path), st.st_mtime_ns, st.st_size))
        return tuple(entries)

    def read_entities(self, source: str) -> tuple[Entity, ...]:
        """Read entity catalog rows directly from `state.sqlite` without opening DuckDB."""
        src = validate_source_id(source)
        if not self.state_db_path.is_file():
            return ()
        sqlite_path = self._resolve_readable_sqlite_path()
        _verify_sqlite_v2(sqlite_path)
        with contextlib.closing(sqlite3.connect(sqlite_path, timeout=30.0)) as con:
            rows = con.execute(
                "SELECT entity_id, name, metadata_json, first_seen_utc, last_seen_utc "
                "FROM entities WHERE source = ? ORDER BY entity_id", (src,),
            ).fetchall()
        return tuple(
            Entity(
                src, str(r[0]), str(r[1]),
                tuple((str(k), str(v)) for k, v in (json.loads(str(r[2])) if r[2] else {}).items()),
                None if r[3] is None else int(r[3]), None if r[4] is None else int(r[4]),
            )
            for r in rows
        )

    def read_entity_hierarchy(self, source: str, *, level: str | None = None) -> tuple[HierarchyEntry, ...]:
        """Read effective-dated hierarchy rows directly from `state.sqlite` without opening DuckDB."""
        src = validate_source_id(source)
        lvl = None if level is None else validate_identifier(level, "level")
        if not self.state_db_path.is_file():
            return ()
        sqlite_path = self._resolve_readable_sqlite_path()
        _verify_sqlite_v2(sqlite_path)
        sql = "SELECT entity_id, level, group_key, start_date, end_date, include_in_parent_rollup FROM entity_hierarchy WHERE source = ?"
        params: list[object] = [src]
        if lvl is not None:
            sql += " AND level = ?"
            params.append(lvl)
        with contextlib.closing(sqlite3.connect(sqlite_path, timeout=30.0)) as con:
            rows = con.execute(sql + " ORDER BY level, entity_id, start_date, group_key", params).fetchall()
        return tuple(
            HierarchyEntry(src, str(r[0]), str(r[1]), str(r[2]), date.fromisoformat(str(r[3])),
                           None if r[4] is None else date.fromisoformat(str(r[4])), bool(r[5]))
            for r in rows
        )

    def _read_sqlite_rows(self, sql: str, params: Sequence[object] = ()) -> list[tuple[Any, ...]]:
        if not self.state_db_path.is_file():
            return []
        sqlite_path = self._resolve_readable_sqlite_path()
        _verify_sqlite_v2(sqlite_path)
        with contextlib.closing(sqlite3.connect(sqlite_path, timeout=30.0)) as con:
            return con.execute(sql, tuple(params)).fetchall()

    def read_reconciliation_audits(
        self, source: str | None = None, *, limit: int | None = None
    ) -> tuple[ReconciliationAudit, ...]:
        """Read reconciliation parity rows from `state.sqlite` in newest-first order."""
        sql = (
            "SELECT source, trading_date, reconciled_utc, matched_slots, missing_live_slots, "
            "max_abs_diff_kw, mean_abs_diff_kw FROM reconciliation_audit"
        )
        params: list[object] = []
        if source is not None:
            sql += " WHERE source = ?"
            params.append(validate_source_id(source))
        sql += " ORDER BY trading_date DESC, source ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(require_pos_int(limit, "limit"))
        rows = self._read_sqlite_rows(sql, params)
        return tuple(
            ReconciliationAudit(str(r[0]), date.fromisoformat(str(r[1])), int(r[2]), int(r[3]), int(r[4]), r[5], r[6])
            for r in rows
        )

    def read_ingest_runs(self, *, limit: int | None = None) -> tuple[IngestRun, ...]:
        """Read ingest/reconcile/poll run rows from `state.sqlite` in newest-first order."""
        sql = (
            "SELECT run_id, command, source, started_utc, finished_utc, status, rows_written, detail "
            "FROM ingest_runs ORDER BY started_utc DESC, run_id DESC"
        )
        params: list[object] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(require_pos_int(limit, "limit"))
        rows = self._read_sqlite_rows(sql, params)
        return tuple(
            IngestRun(int(r[0]), str(r[1]), str(r[2]), int(r[3]), None if r[4] is None else int(r[4]), str(r[5]), int(r[6]), str(r[7]))
            for r in rows
        )

    def read_backups(self, *, limit: int | None = None) -> tuple[BackupRecord, ...]:
        """Read GCS backup history rows from `state.sqlite` in newest-first order."""
        sql = (
            "SELECT snapshot_id, created_utc, bucket_uri, file_count, total_bytes, manifest_sha256 "
            "FROM backup_history ORDER BY created_utc DESC, snapshot_id DESC"
        )
        params: list[object] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(require_pos_int(limit, "limit"))
        rows = self._read_sqlite_rows(sql, params)
        return tuple(
            BackupRecord(str(r[0]), int(r[1]), str(r[2]), int(r[3]), int(r[4]), str(r[5]))
            for r in rows
        )

    def prepare_hierarchy_map(
        self, con: duckdb.DuckDBPyConnection | ScopedDuckDbConnection,
        source: str, level: str, *, tz: str, start_utc: int, end_utc: int, keys: Sequence[str] = (),
    ) -> tuple[ResolvedHierarchySpan, ...]:
        """Resolve effective-dated hierarchy rows into disjoint UTC spans and load `_hier_map`."""
        entries = self.read_entity_hierarchy(source, level=level)
        spans = resolve_hierarchy_intervals(entries, tz=tz, start_utc=start_utc, end_utc=end_utc, keys=keys)
        load_hier_map(con, spans)
        return spans

    def _inspect_clean_and_live(
        self, con: duckdb.DuckDBPyConnection | None, src: str, files: list[tuple[tuple[str, int, int], pathlib.Path]],
        live_ranges: dict[tuple[str, int, int], tuple[int, int]],
        live_nm: dict[tuple[str, int, int], tuple[int, int, int]],
    ) -> tuple[tuple[int | None, int | None], int, list[tuple[str, int, int]]]:
        clean = [(k, p) for k, p in sorted(files) if k not in live_ranges]
        overlap_keys = [k for k, _ in sorted(files) if k in live_ranges]
        pq_keys = {k for k, _ in files}
        bounds: tuple[int | None, int | None] = (None, None)
        total = 0
        if clean and con is not None:
            counts = _clean_parquet_counts(con, [p for _, p in clean])
            non_empty = [p for _, p in clean if counts.get(p, 0) > 0]
            total += sum(counts.values())
            for edge in ({non_empty[0], non_empty[-1]} if non_empty else ()):
                row = con.execute(
                    f"SELECT MIN(timestamp_utc), MAX(timestamp_utc) FROM read_parquet('{_qpath(edge)}') WHERE NOT is_missing"
                ).fetchone()
                if row is not None:
                    lo, hi = row
                    bounds = _merge_bounds(bounds, None if lo is None else int(lo), None if hi is None else int(hi))
        for k, (lo, hi, cnt) in live_nm.items():
            if k[0] == src and k not in pq_keys:
                total += cnt
                bounds = _merge_bounds(bounds, lo, hi)
        return bounds, total, overlap_keys

    def _inspect_overlap_months(
        self, src: str, bounds: tuple[int | None, int | None], total: int, overlap_keys: Sequence[tuple[str, int, int]]
    ) -> tuple[tuple[int | None, int | None], int]:
        for _, y, m in overlap_keys:
            m_start, m_end = _month_bounds_utc(y, m)
            with self.open_query_connection(
                source=src, start_utc=m_start, end_utc=m_end, include_covariates=False, include_dimensions=False
            ) as ocon:
                row = ocon.execute(
                    "SELECT MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) FROM v_observations WHERE NOT is_missing"
                ).fetchone()
            if row is not None:
                lo, hi, cnt = row
                total += int(cnt)
                bounds = _merge_bounds(bounds, None if lo is None else int(lo), None if hi is None else int(hi))
        return bounds, total

    def inspect_source_freshness(self, sources: Sequence[str] | None = None) -> dict[str, SourceFreshnessStats]:
        """Compute exact per-source bounds and non-missing counts using Parquet footers + boundary/overlap slices."""
        wanted = None if sources is None else tuple(validate_source_id(s) for s in sources)
        sqlite_path = self._resolve_readable_sqlite_path() if self.state_db_path.is_file() else self.state_db_path
        ent_counts, live_ranges, live_nm = _read_sqlite_freshness_inputs(sqlite_path)
        by_src: dict[str, list[tuple[tuple[str, int, int], pathlib.Path]]] = defaultdict(list)
        for p in self._glob_partitions(self.observations_dir, None):
            key = _parse_partition_key(p)
            if key is not None and (wanted is None or key[0] in wanted):
                by_src[key[0]].append((key, p))
        all_srcs = sorted(set(wanted) if wanted is not None else (set(by_src) | set(ent_counts) | {k[0] for k in live_nm}))
        partials: dict[str, tuple[tuple[int | None, int | None], int, list[tuple[str, int, int]]]] = {}
        # Close the footer connection before opening overlap-month connections so peak RAM stays at 1x limit.
        if any(by_src.get(s) for s in all_srcs):
            with _make_connection_temp_dir(self.data_dir, "fresh_") as fresh_tmp, duckdb.connect(":memory:") as con:
                _configure_duckdb(con, memory_limit_mb=self._memory_limit_mb, threads=self._threads, temp_dir=pathlib.Path(fresh_tmp))
                for src in all_srcs:
                    partials[src] = self._inspect_clean_and_live(con, src, by_src.get(src, []), live_ranges, live_nm)
        else:
            for src in all_srcs:
                partials[src] = self._inspect_clean_and_live(None, src, [], live_ranges, live_nm)
        result: dict[str, SourceFreshnessStats] = {}
        for src in all_srcs:
            bounds, total, overlap_keys = partials[src]
            bounds, total = self._inspect_overlap_months(src, bounds, total, overlap_keys)
            result[src] = SourceFreshnessStats(src, bounds[0], bounds[1], total, ent_counts.get(src, 0))
        return result
