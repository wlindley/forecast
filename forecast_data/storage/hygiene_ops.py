from __future__ import annotations

import contextlib
import csv
import os
import pathlib
import sqlite3
import tempfile
import uuid
from collections.abc import Sequence

import duckdb

from forecast_data.hygiene import (
    CleanerRuleReport,
    ObservationCleaner,
    SourceHygieneReport,
    SqlPredicate,
    combine_violation_predicates,
)
from forecast_data.models import SCHEMA_VERSION, SchemaVersionError, validate_source_id
from forecast_data.storage.query_helpers import sql_quote

_OBS_COLS: tuple[tuple[str, str], ...] = (
    ("timestamp_utc", "BIGINT"),
    ("entity_id", "VARCHAR"),
    ("load_kw", "DOUBLE"),
    ("is_missing", "BOOLEAN"),
    ("quality", "VARCHAR"),
)
_OBS_COL_NAMES = tuple(name for name, _ in _OBS_COLS)
_CHUNK_ROWS = 50_000


def _configure_con(
    con: duckdb.DuckDBPyConnection, *, memory_limit_mb: int, threads: int, temp_dir: pathlib.Path
) -> None:
    con.execute(f"SET memory_limit = '{memory_limit_mb}MiB'")
    con.execute(f"SET threads = {threads}")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET temp_directory = '{sql_quote(temp_dir)}'")


def _verify_obs_schema(con: duckdb.DuckDBPyConnection, path: pathlib.Path) -> None:
    cols = [
        str(r[0])
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{sql_quote(path)}', hive_partitioning=false)"
        ).fetchall()
    ]
    if tuple(cols) != _OBS_COL_NAMES:
        raise SchemaVersionError(
            f"Incompatible Parquet schema at {path}: found {cols}, expected {list(_OBS_COL_NAMES)} (v{SCHEMA_VERSION})."
        )


def _open_sqlite(db_path: pathlib.Path, *, read_only: bool) -> sqlite3.Connection:
    if read_only and not os.access(db_path, os.W_OK):
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    else:
        con = sqlite3.connect(db_path, timeout=30.0)
    ver_row = con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    if ver_row is None or str(ver_row[0]) != str(SCHEMA_VERSION):
        con.close()
        raise SchemaVersionError(f"Incompatible state.sqlite schema at {db_path}")
    return con


def _rewrite_parquet_sql(
    con: duckdb.DuckDBPyConnection, path: pathlib.Path, combined: SqlPredicate
) -> None:
    tmp_path = path.parent / f".hygiene.{os.getpid()}.{uuid.uuid4().hex}.parquet.tmp"
    cond = combined.where_sql
    sql = (
        "COPY (SELECT timestamp_utc, entity_id, "
        f"CASE WHEN {cond} THEN NULL ELSE load_kw END AS load_kw, "
        f"CASE WHEN {cond} THEN TRUE ELSE is_missing END AS is_missing, quality "
        f"FROM read_parquet('{sql_quote(path)}') ORDER BY entity_id, timestamp_utc) "
        f"TO '{sql_quote(tmp_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    try:
        con.execute(sql, [*combined.params, *combined.params])
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _scan_parquet_sql(
    partitions: Sequence[pathlib.Path],
    cleaners: Sequence[ObservationCleaner],
    combined: SqlPredicate,
    *,
    dry_run: bool,
    memory_limit_mb: int,
    threads: int,
    rule_counts: dict[str, int],
) -> tuple[int, int]:
    if not partitions:
        return 0, 0
    preds = [p for c in cleaners if (p := c.sql_violation_predicate()) is not None]
    count_exprs = [f"COUNT(*) FILTER (WHERE {combined.where_sql})", *(f"COUNT(*) FILTER (WHERE {p.where_sql})" for p in preds)]
    count_params = [*combined.params, *(arg for p in preds for arg in p.params)]
    flagged_total = modified = 0
    with tempfile.TemporaryDirectory(prefix="hygiene_duck_") as tmp_dir, duckdb.connect(":memory:") as con:
        _configure_con(con, memory_limit_mb=memory_limit_mb, threads=threads, temp_dir=pathlib.Path(tmp_dir))
        for path in partitions:
            _verify_obs_schema(con, path)
            row = con.execute(f"SELECT {', '.join(count_exprs)} FROM read_parquet('{sql_quote(path)}')", count_params).fetchone()
            assert row is not None
            part_flagged = int(row[0])
            flagged_total += part_flagged
            for idx, cleaner in enumerate(cleaners, start=1):
                rule_counts[cleaner.name] += int(row[idx])
            if part_flagged > 0 and not dry_run:
                _rewrite_parquet_sql(con, path, combined)
                modified += 1
    return flagged_total, modified


def _scan_sqlite_sql(
    db_path: pathlib.Path,
    source: str,
    cleaners: Sequence[ObservationCleaner],
    combined: SqlPredicate,
    *,
    dry_run: bool,
    rule_counts: dict[str, int],
) -> int:
    if not db_path.is_file():
        return 0
    with contextlib.closing(_open_sqlite(db_path, read_only=dry_run)) as con:
        row = con.execute(
            f"SELECT COUNT(*) FROM live_observations WHERE source = ? AND ({combined.where_sql})",
            [source, *combined.params],
        ).fetchone()
        flagged = 0 if row is None else int(row[0])
        for cleaner in cleaners:
            pred = cleaner.sql_violation_predicate()
            assert pred is not None
            r = con.execute(
                f"SELECT COUNT(*) FROM live_observations WHERE source = ? AND ({pred.where_sql})",
                [source, *pred.params],
            ).fetchone()
            rule_counts[cleaner.name] += 0 if r is None else int(r[0])
        if flagged > 0 and not dry_run:
            with con:
                con.execute(
                    f"UPDATE live_observations SET load_kw = NULL, is_missing = 1 "
                    f"WHERE source = ? AND ({combined.where_sql})",
                    [source, *combined.params],
                )
    return flagged


def _eval_row_cleaners(
    cleaners: Sequence[ObservationCleaner],
    ts: int,
    entity_id: str,
    load_kw: float | None,
    is_missing: bool,
    rule_counts: dict[str, int],
) -> bool:
    if is_missing or load_kw is None:
        return True
    valid = True
    for cleaner in cleaners:
        if not cleaner.is_valid_load(load_kw, entity_id=entity_id, timestamp_utc=ts):
            rule_counts[cleaner.name] += 1
            valid = False
    return valid


def _rewrite_parquet_python(
    con: duckdb.DuckDBPyConnection, path: pathlib.Path, cleaners: Sequence[ObservationCleaner]
) -> None:
    col_spec = "{" + ", ".join(f"'{n}': '{t}'" for n, t in _OBS_COLS) + "}"
    tmp_path = path.parent / f".hygiene.{os.getpid()}.{uuid.uuid4().hex}.parquet.tmp"
    dummy_counts = {c.name: 0 for c in cleaners}
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as stage_dir:
            csv_path = pathlib.Path(stage_dir) / "cleaned.csv"
            cur = con.execute(f"SELECT timestamp_utc, entity_id, load_kw, is_missing, quality FROM read_parquet('{sql_quote(path)}')")
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                while rows := cur.fetchmany(_CHUNK_ROWS):
                    out: list[tuple[object, ...]] = []
                    for ts, eid, kw, miss, qual in rows:
                        ok = _eval_row_cleaners(cleaners, int(ts), str(eid), kw, bool(miss), dummy_counts)
                        out.append((ts, eid, kw if ok else None, bool(miss) or not ok, qual))
                    writer.writerows(out)
            con.execute(
                f"COPY (SELECT timestamp_utc, entity_id, load_kw, is_missing, quality "
                f"FROM read_csv('{sql_quote(csv_path)}', header=false, columns={col_spec}) "
                f"ORDER BY entity_id, timestamp_utc) TO '{sql_quote(tmp_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _scan_parquet_python(
    partitions: Sequence[pathlib.Path],
    cleaners: Sequence[ObservationCleaner],
    *,
    dry_run: bool,
    memory_limit_mb: int,
    threads: int,
    rule_counts: dict[str, int],
) -> tuple[int, int]:
    if not partitions:
        return 0, 0
    flagged_total = modified = 0
    with tempfile.TemporaryDirectory(prefix="hygiene_duck_") as tmp_dir, duckdb.connect(":memory:") as con:
        _configure_con(con, memory_limit_mb=memory_limit_mb, threads=threads, temp_dir=pathlib.Path(tmp_dir))
        for path in partitions:
            _verify_obs_schema(con, path)
            part_flagged = 0
            cur = con.execute(f"SELECT timestamp_utc, entity_id, load_kw, is_missing FROM read_parquet('{sql_quote(path)}')")
            while rows := cur.fetchmany(_CHUNK_ROWS):
                for ts, eid, kw, miss in rows:
                    if not _eval_row_cleaners(cleaners, int(ts), str(eid), kw, bool(miss), rule_counts):
                        part_flagged += 1
            flagged_total += part_flagged
            if part_flagged > 0 and not dry_run:
                _rewrite_parquet_python(con, path, cleaners)
                modified += 1
    return flagged_total, modified


def _scan_sqlite_python(
    db_path: pathlib.Path,
    source: str,
    cleaners: Sequence[ObservationCleaner],
    *,
    dry_run: bool,
    rule_counts: dict[str, int],
) -> int:
    if not db_path.is_file():
        return 0
    bad_keys: list[tuple[str, str, int]] = []
    with contextlib.closing(_open_sqlite(db_path, read_only=dry_run)) as con:
        cur = con.execute(
            "SELECT timestamp_utc, entity_id, load_kw FROM live_observations WHERE source = ? AND is_missing = 0",
            (source,),
        )
        while rows := cur.fetchmany(_CHUNK_ROWS):
            for ts, eid, kw in rows:
                if not _eval_row_cleaners(cleaners, int(ts), str(eid), kw, False, rule_counts):
                    bad_keys.append((source, str(eid), int(ts)))
        if bad_keys and not dry_run:
            with con:
                con.executemany(
                    "UPDATE live_observations SET load_kw = NULL, is_missing = 1 "
                    "WHERE source = ? AND entity_id = ? AND timestamp_utc = ?",
                    bad_keys,
                )
    return len(bad_keys)


def run_source_hygiene(
    partitions: Sequence[pathlib.Path],
    state_db_path: pathlib.Path,
    source: str,
    cleaners: Sequence[ObservationCleaner],
    *,
    dry_run: bool = True,
    memory_limit_mb: int = 512,
    threads: int = 2,
) -> SourceHygieneReport:
    src = validate_source_id(source)
    if not cleaners:
        return SourceHygieneReport(src, dry_run, (), 0, 0, 0, 0, ())
    rule_counts = {c.name: 0 for c in cleaners}
    combined = combine_violation_predicates(cleaners)
    if combined is not None:
        pq_flagged, pq_mod = _scan_parquet_sql(
            partitions, cleaners, combined, dry_run=dry_run,
            memory_limit_mb=memory_limit_mb, threads=threads, rule_counts=rule_counts,
        )
        sq_flagged = _scan_sqlite_sql(state_db_path, src, cleaners, combined, dry_run=dry_run, rule_counts=rule_counts)
    else:
        pq_flagged, pq_mod = _scan_parquet_python(
            partitions, cleaners, dry_run=dry_run,
            memory_limit_mb=memory_limit_mb, threads=threads, rule_counts=rule_counts,
        )
        sq_flagged = _scan_sqlite_python(state_db_path, src, cleaners, dry_run=dry_run, rule_counts=rule_counts)
    by_rule = tuple(CleanerRuleReport(c.name, rule_counts[c.name]) for c in cleaners)
    return SourceHygieneReport(
        src, dry_run, tuple(c.name for c in cleaners), len(partitions), pq_mod, pq_flagged, sq_flagged, by_rule,
    )
