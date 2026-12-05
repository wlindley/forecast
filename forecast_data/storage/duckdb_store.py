"""Hive-partitioned zstd Parquet writers, SQLite compaction, and unified DuckDB views.

User docs:
    Construct `DuckDbParquetStore(data_dir)` to atomically write monthly
    zstd-compressed Parquet partitions (`write_observations`,
    `write_nz_covariates`, `write_heatpump_covariates`), compact rows from
    `state.sqlite` (`compact_from_sqlite`), open unified in-memory DuckDB
    views (`open_query_connection`), and query NZ 4-level rollups or
    HeatpumpMonitor fleet/cohort aggregates.

Maintainer docs:
    Depends only on `forecast_data.models`, `duckdb`, and Python stdlib
    (no import of `state.py`, preserving the strict one-way DAG). Every
    Parquet write stages into a sibling temp file and swaps via `os.replace`,
    deduplicating per `(entity_id, timestamp_utc)` with `reconciled` winning
    over `live`.
"""
from __future__ import annotations

import csv
import os
import pathlib
import sqlite3
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import duckdb

from forecast_data.models import HeatpumpCovariate, NzCovariate, Observation, Quality, Source

_OBS_COLS = (
    ("timestamp_utc", "BIGINT"), ("entity_id", "VARCHAR"),
    ("load_kw", "DOUBLE"), ("is_missing", "BOOLEAN"), ("quality", "VARCHAR"),
)
_NZ_COV_COLS = (
    ("timestamp_utc", "BIGINT"), ("entity_id", "VARCHAR"), ("generation_kw", "DOUBLE"),
    ("price_nzd_per_mwh", "DOUBLE"), ("is_dead", "BOOLEAN"), ("is_disconnected", "BOOLEAN"),
    ("quality", "VARCHAR"),
)
_HP_COV_COLS = (
    ("timestamp_utc", "BIGINT"), ("entity_id", "VARCHAR"), ("immersion_kw", "DOUBLE"),
    ("heat_kw", "DOUBLE"), ("outside_temp_c", "DOUBLE"), ("room_temp_c", "DOUBLE"),
    ("quality", "VARCHAR"),
)
_EMPTY_OBS_SQL = (
    "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS source, "
    "CAST(NULL AS VARCHAR) AS entity_id, CAST(NULL AS DOUBLE) AS load_kw, "
    "CAST(NULL AS BOOLEAN) AS is_missing, CAST(NULL AS VARCHAR) AS quality WHERE FALSE"
)
_EMPTY_COV_SQL = (
    "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS source, "
    "CAST(NULL AS VARCHAR) AS entity_id, CAST(NULL AS DOUBLE) AS generation_kw, "
    "CAST(NULL AS DOUBLE) AS price_nzd_per_mwh, CAST(NULL AS BOOLEAN) AS is_dead, "
    "CAST(NULL AS BOOLEAN) AS is_disconnected, CAST(NULL AS DOUBLE) AS immersion_kw, "
    "CAST(NULL AS DOUBLE) AS heat_kw, CAST(NULL AS DOUBLE) AS outside_temp_c, "
    "CAST(NULL AS DOUBLE) AS room_temp_c, CAST(NULL AS VARCHAR) AS quality WHERE FALSE"
)
_EMPTY_ENTITIES_SQL = (
    "SELECT CAST(NULL AS VARCHAR) AS source, CAST(NULL AS VARCHAR) AS entity_id, "
    "CAST(NULL AS VARCHAR) AS name, CAST(NULL AS VARCHAR) AS metadata_json, "
    "CAST(NULL AS BIGINT) AS first_seen_utc, CAST(NULL AS BIGINT) AS last_seen_utc WHERE FALSE"
)
_EMPTY_HIER_SQL = (
    "SELECT CAST(NULL AS VARCHAR) AS poc, CAST(NULL AS VARCHAR) AS network, "
    "CAST(NULL AS VARCHAR) AS island, CAST(NULL AS VARCHAR) AS region, "
    "CAST(NULL AS VARCHAR) AS reconciliation_type, CAST(NULL AS VARCHAR) AS start_date, "
    "CAST(NULL AS VARCHAR) AS end_date, CAST(NULL AS VARCHAR) AS embedded_under_poc, "
    "CAST(NULL AS INTEGER) AS include_in_parent_rollup WHERE FALSE"
)


@dataclass(frozen=True)
class CompactionSummary:
    observations_compacted: int
    covariates_compacted: int
    partitions_written: int


@dataclass(frozen=True)
class NzRollupPoint:
    timestamp_utc: int
    group_key: str
    load_kw: float | None
    active_pocs: int


@dataclass(frozen=True)
class HeatpumpAggregatePoint:
    timestamp_utc: int
    load_kw: float | None
    active_entities: int
    cohort_size: int | None = None


_NZ_LEVEL_EXPR = {
    "nz_total": "'NZ'",
    "island": "h.island",
    "region": "h.region",
    "network": "h.network",
}


def _nz_rollup_sql(level: str, has_key: bool) -> str:
    if level == "gxp":
        key_filter = "AND entity_id = ? " if has_key else ""
        return (
            "SELECT timestamp_utc, entity_id AS group_key, "
            "SUM(load_kw) FILTER (WHERE NOT is_missing) AS load_kw, "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_pocs "
            f"FROM v_observations WHERE source = 'nz_emi' AND timestamp_utc >= ? AND timestamp_utc < ? {key_filter}"
            "GROUP BY timestamp_utc, entity_id ORDER BY timestamp_utc, entity_id"
        )
    if level not in _NZ_LEVEL_EXPR:
        raise ValueError(f"Unsupported NZ rollup level: {level!r}")
    grp = _NZ_LEVEL_EXPR[level]
    key_filter = "WHERE group_key = ? " if has_key else ""
    # Effective-dated Pacific/Auckland join excluding EN/NP embedded nodes from parent rollups.
    return (
        f"WITH matched AS (SELECT o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, {grp} AS group_key "
        "FROM v_observations o JOIN v_nz_hierarchy h ON o.entity_id = h.poc "
        "AND CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE 'Pacific/Auckland') AS DATE) >= CAST(h.start_date AS DATE) "
        "AND (h.end_date IS NULL OR CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE 'Pacific/Auckland') AS DATE) <= CAST(h.end_date AS DATE)) "
        "WHERE o.source = 'nz_emi' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.network ASC) = 1) "
        f"SELECT timestamp_utc, group_key, SUM(load_kw) FILTER (WHERE NOT is_missing), "
        f"COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM matched {key_filter}"
        "GROUP BY timestamp_utc, group_key ORDER BY timestamp_utc, group_key"
    )


def _qpath(path: pathlib.Path | str) -> str:
    return str(path).replace("'", "''")


def _csv_col_spec(columns: Sequence[tuple[str, str]]) -> str:
    return "{" + ", ".join(f"'{name}': '{dtype}'" for name, dtype in columns) + "}"


def _build_merge_copy_sql(
    target: pathlib.Path, csv_path: pathlib.Path, tmp_parquet: pathlib.Path, columns: Sequence[tuple[str, str]]
) -> str:
    col_names = ", ".join(name for name, _ in columns)
    incoming = (
        f"SELECT {col_names}, 1 AS _prio FROM read_csv('{_qpath(csv_path)}', "
        f"header=false, columns={_csv_col_spec(columns)})"
    )
    if target.is_file():
        combined = f"SELECT {col_names}, 0 AS _prio FROM read_parquet('{_qpath(target)}') UNION ALL {incoming}"
    else:
        combined = incoming
    return (
        f"COPY (SELECT {col_names} FROM ({combined}) "
        "QUALIFY row_number() OVER (PARTITION BY entity_id, timestamp_utc "
        "ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _prio DESC) = 1 "
        "ORDER BY entity_id, timestamp_utc) "
        f"TO '{_qpath(tmp_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def _write_partition_atomic(
    target: pathlib.Path,
    columns: Sequence[tuple[str, str]],
    rows: list[tuple[object, ...]],
) -> None:
    """Merge `rows` with existing Parquet at `target` and swap atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = target.parent / f".part.{os.getpid()}.{uuid.uuid4().hex}.parquet.tmp"
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as stage_dir:
            csv_path = pathlib.Path(stage_dir) / "incoming.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(rows)
            sql = _build_merge_copy_sql(target, csv_path, tmp_parquet, columns)
            with duckdb.connect(":memory:") as con:
                con.execute(sql)
        os.replace(tmp_parquet, target)
    except Exception:
        tmp_parquet.unlink(missing_ok=True)
        raise


def _sqlite_filter_clause(cutoff_utc: int | None, only_reconciled: bool) -> tuple[str, list[object]]:
    clauses: list[str] = []
    args: list[object] = []
    if cutoff_utc is not None:
        clauses.append("timestamp_utc < ?")
        args.append(cutoff_utc)
    if only_reconciled:
        clauses.append("quality = 'reconciled'")
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", args


def _read_sqlite_buffer(
    db_path: pathlib.Path, where_sql: str, args: list[object]
) -> tuple[list[Observation], list[NzCovariate], list[HeatpumpCovariate]]:
    with sqlite3.connect(db_path, timeout=30.0) as con:
        obs_rows = con.execute(
            f"SELECT timestamp_utc, source, entity_id, load_kw, is_missing, quality "
            f"FROM live_observations {where_sql}", args,
        ).fetchall()
        cov_rows = con.execute(
            f"SELECT timestamp_utc, source, entity_id, generation_kw, price_nzd_per_mwh, "
            f"is_dead, is_disconnected, immersion_kw, heat_kw, outside_temp_c, room_temp_c, quality "
            f"FROM live_covariates {where_sql}", args,
        ).fetchall()
    obs = [Observation(int(r[0]), Source(r[1]), r[2], r[3], bool(r[4]), Quality(r[5])) for r in obs_rows]
    nz_cov = [
        NzCovariate(int(r[0]), r[2], r[3], r[4], bool(r[5]), bool(r[6]), Quality(r[11]))
        for r in cov_rows if r[1] == Source.NZ_EMI.value
    ]
    hp_cov = [
        HeatpumpCovariate(int(r[0]), r[2], r[7], r[8], r[9], r[10], Quality(r[11]))
        for r in cov_rows if r[1] == Source.HEATPUMP.value
    ]
    return obs, nz_cov, hp_cov


def _dedupe_view_sql(parts: list[str], cols: str, empty_sql: str) -> str:
    if not parts:
        return empty_sql
    union_sql = " UNION ALL ".join(parts)
    return (
        f"SELECT {cols} FROM ({union_sql}) "
        "QUALIFY row_number() OVER (PARTITION BY source, entity_id, timestamp_utc "
        "ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _layer DESC) = 1"
    )


class DuckDbParquetStore:
    """Manages Hive-partitioned Parquet files and unified DuckDB analytical views."""

    def __init__(self, data_dir: pathlib.Path | str) -> None:
        self.data_dir = pathlib.Path(data_dir)
        self.state_db_path = self.data_dir / "state.sqlite"
        self.observations_dir = self.data_dir / "parquet" / "observations"
        self.covariates_dir = self.data_dir / "parquet" / "covariates"

    def partition_path(self, dataset: str, source: Source, year: int, month: int) -> pathlib.Path:
        root = self.observations_dir if dataset == "observations" else self.covariates_dir
        return root / f"source={source.value}" / f"year={year:04d}" / f"month={month:02d}" / "part.parquet"

    def _write_grouped(
        self, dataset: str, columns: Sequence[tuple[str, str]],
        grouped: dict[tuple[Source, int, int], list[tuple[object, ...]]],
    ) -> int:
        written = 0
        for (source, year, month), batch in sorted(grouped.items(), key=lambda kv: (kv[0][0].value, kv[0][1], kv[0][2])):
            _write_partition_atomic(self.partition_path(dataset, source, year, month), columns, batch)
            written += len(batch)
        return written

    def write_observations(self, rows: Iterable[Observation]) -> int:
        grouped: dict[tuple[Source, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for o in rows:
            y, m = o.year_month
            grouped[(o.source, y, m)].append((o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, o.quality.value))
        return self._write_grouped("observations", _OBS_COLS, grouped)

    def write_nz_covariates(self, rows: Iterable[NzCovariate]) -> int:
        grouped: dict[tuple[Source, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for c in rows:
            y, m = c.year_month
            grouped[(Source.NZ_EMI, y, m)].append((
                c.timestamp_utc, c.entity_id, c.generation_kw, c.price_nzd_per_mwh,
                c.is_dead, c.is_disconnected, c.quality.value,
            ))
        return self._write_grouped("covariates", _NZ_COV_COLS, grouped)

    def write_heatpump_covariates(self, rows: Iterable[HeatpumpCovariate]) -> int:
        grouped: dict[tuple[Source, int, int], list[tuple[object, ...]]] = defaultdict(list)
        for c in rows:
            y, m = c.year_month
            grouped[(Source.HEATPUMP, y, m)].append((
                c.timestamp_utc, c.entity_id, c.immersion_kw, c.heat_kw,
                c.outside_temp_c, c.room_temp_c, c.quality.value,
            ))
        return self._write_grouped("covariates", _HP_COV_COLS, grouped)

    def compact_from_sqlite(
        self, *, cutoff_utc: int | None = None, only_reconciled: bool = False, prune_sqlite: bool = True
    ) -> CompactionSummary:
        """Move eligible rows from `state.sqlite` into monthly Parquet partitions."""
        if not self.state_db_path.is_file():
            return CompactionSummary(0, 0, 0)
        where_sql, args = _sqlite_filter_clause(cutoff_utc, only_reconciled)
        obs, nz_cov, hp_cov = _read_sqlite_buffer(self.state_db_path, where_sql, args)
        partitions = (
            {(o.source, *o.year_month) for o in obs}
            | {(Source.NZ_EMI, *c.year_month) for c in nz_cov}
            | {(Source.HEATPUMP, *c.year_month) for c in hp_cov}
        )
        self.write_observations(obs)
        self.write_nz_covariates(nz_cov)
        self.write_heatpump_covariates(hp_cov)
        if prune_sqlite and (obs or nz_cov or hp_cov):
            with sqlite3.connect(self.state_db_path, timeout=30.0) as con:
                con.execute(f"DELETE FROM live_observations {where_sql}", args)
                con.execute(f"DELETE FROM live_covariates {where_sql}", args)
        return CompactionSummary(len(obs), len(nz_cov) + len(hp_cov), len(partitions))

    def _obs_view_parts(self, has_sqlite: bool) -> list[str]:
        parts: list[str] = []
        if any(self.observations_dir.glob("source=*/year=*/month=*/part.parquet")):
            glob = _qpath(self.observations_dir / "source=*/year=*/month=*/part.parquet")
            parts.append(
                f"SELECT timestamp_utc, CAST(source AS VARCHAR) AS source, entity_id, load_kw, "
                f"is_missing, quality, 0 AS _layer FROM read_parquet('{glob}', hive_partitioning=true)"
            )
        if has_sqlite:
            parts.append(
                "SELECT timestamp_utc, source, entity_id, load_kw, (is_missing != 0) AS is_missing, "
                "quality, 1 AS _layer FROM state_db.live_observations"
            )
        return parts

    def _cov_view_parts(self, has_sqlite: bool) -> list[str]:
        parts: list[str] = []
        nz_glob = self.covariates_dir / "source=nz_emi" / "year=*" / "month=*" / "part.parquet"
        if any(self.covariates_dir.glob("source=nz_emi/year=*/month=*/part.parquet")):
            parts.append(
                "SELECT timestamp_utc, 'nz_emi' AS source, entity_id, generation_kw, price_nzd_per_mwh, "
                "is_dead, is_disconnected, CAST(NULL AS DOUBLE) AS immersion_kw, CAST(NULL AS DOUBLE) AS heat_kw, "
                "CAST(NULL AS DOUBLE) AS outside_temp_c, CAST(NULL AS DOUBLE) AS room_temp_c, quality, 0 AS _layer "
                f"FROM read_parquet('{_qpath(nz_glob)}')"
            )
        hp_glob = self.covariates_dir / "source=heatpump" / "year=*" / "month=*" / "part.parquet"
        if any(self.covariates_dir.glob("source=heatpump/year=*/month=*/part.parquet")):
            parts.append(
                "SELECT timestamp_utc, 'heatpump' AS source, entity_id, CAST(NULL AS DOUBLE) AS generation_kw, "
                "CAST(NULL AS DOUBLE) AS price_nzd_per_mwh, CAST(NULL AS BOOLEAN) AS is_dead, "
                "CAST(NULL AS BOOLEAN) AS is_disconnected, immersion_kw, heat_kw, outside_temp_c, room_temp_c, "
                f"quality, 0 AS _layer FROM read_parquet('{_qpath(hp_glob)}')"
            )
        if has_sqlite:
            parts.append(
                "SELECT timestamp_utc, source, entity_id, generation_kw, price_nzd_per_mwh, "
                "(is_dead != 0) AS is_dead, (is_disconnected != 0) AS is_disconnected, immersion_kw, heat_kw, "
                "outside_temp_c, room_temp_c, quality, 1 AS _layer FROM state_db.live_covariates"
            )
        return parts

    def open_query_connection(self) -> duckdb.DuckDBPyConnection:
        """Open an in-memory DuckDB connection exposing unified Parquet + SQLite views."""
        con = duckdb.connect(":memory:")
        has_sqlite = self.state_db_path.is_file()
        if has_sqlite:
            con.execute(f"ATTACH '{_qpath(self.state_db_path)}' AS state_db (TYPE SQLITE, READ_ONLY)")
            con.execute("CREATE VIEW v_entities AS SELECT * FROM state_db.entities")
            con.execute("CREATE VIEW v_nz_hierarchy AS SELECT * FROM state_db.nz_hierarchy")
        else:
            con.execute(f"CREATE VIEW v_entities AS {_EMPTY_ENTITIES_SQL}")
            con.execute(f"CREATE VIEW v_nz_hierarchy AS {_EMPTY_HIER_SQL}")
        obs_sql = _dedupe_view_sql(
            self._obs_view_parts(has_sqlite),
            "timestamp_utc, source, entity_id, load_kw, is_missing, quality", _EMPTY_OBS_SQL,
        )
        cov_sql = _dedupe_view_sql(
            self._cov_view_parts(has_sqlite),
            "timestamp_utc, source, entity_id, generation_kw, price_nzd_per_mwh, is_dead, "
            "is_disconnected, immersion_kw, heat_kw, outside_temp_c, room_temp_c, quality", _EMPTY_COV_SQL,
        )
        con.execute(f"CREATE VIEW v_observations AS {obs_sql}")
        con.execute(f"CREATE VIEW v_covariates AS {cov_sql}")
        return con

    def query_nz_rollup(
        self, level: str, start_utc: int, end_utc: int, *, group_key: str | None = None
    ) -> tuple[NzRollupPoint, ...]:
        """Aggregate NZ EMI load at `nz_total|island|region|network|gxp` over `[start, end)`."""
        sql = _nz_rollup_sql(level, group_key is not None)
        params: list[object] = [start_utc, end_utc] + ([group_key] if group_key is not None else [])
        with self.open_query_connection() as con:
            rows = con.execute(sql, params).fetchall()
        return tuple(NzRollupPoint(int(r[0]), str(r[1]), r[2], int(r[3])) for r in rows)

    def _query_fixed_cohort(
        self, con: duckdb.DuckDBPyConnection, start_utc: int, end_utc: int, cohort_before_utc: int
    ) -> tuple[HeatpumpAggregatePoint, ...]:
        cohort_size = int(con.execute(
            "SELECT COUNT(*) FROM v_entities WHERE source = 'heatpump' "
            "AND first_seen_utc IS NOT NULL AND first_seen_utc < ?", [cohort_before_utc],
        ).fetchone()[0])
        rows = con.execute(
            "SELECT o.timestamp_utc, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing), "
            "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) "
            "FROM v_observations o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = 'heatpump' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? "
            "GROUP BY o.timestamp_utc ORDER BY o.timestamp_utc",
            [start_utc, end_utc, cohort_before_utc],
        ).fetchall()
        return tuple(HeatpumpAggregatePoint(int(r[0]), r[1], int(r[2]), cohort_size) for r in rows)

    def query_heatpump_aggregate(
        self, mode: str, start_utc: int, end_utc: int, *, cohort_before_utc: int | None = None
    ) -> tuple[HeatpumpAggregatePoint, ...]:
        """Compute HPM `fleet_total`, `per_active_mean`, or `fixed_cohort` series."""
        if mode not in ("fleet_total", "per_active_mean", "fixed_cohort"):
            raise ValueError(f"Unsupported heatpump aggregate mode: {mode!r}")
        if mode == "fixed_cohort" and cohort_before_utc is None:
            raise ValueError("cohort_before_utc is required for fixed_cohort mode")
        agg = "AVG(o.load_kw)" if mode == "per_active_mean" else "SUM(o.load_kw)"
        with self.open_query_connection() as con:
            if mode == "fixed_cohort":
                assert cohort_before_utc is not None
                return self._query_fixed_cohort(con, start_utc, end_utc, cohort_before_utc)
            rows = con.execute(
                f"SELECT o.timestamp_utc, {agg} FILTER (WHERE NOT o.is_missing), "
                "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) "
                "FROM v_observations o WHERE o.source = 'heatpump' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
                "GROUP BY o.timestamp_utc ORDER BY o.timestamp_utc", [start_utc, end_utc],
            ).fetchall()
        return tuple(HeatpumpAggregatePoint(int(r[0]), r[1], int(r[2])) for r in rows)
