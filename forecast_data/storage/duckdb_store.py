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
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence

import duckdb

from forecast_data.models import HeatpumpCovariate, NzCovariate, Observation, Source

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


def _qpath(path: pathlib.Path | str) -> str:
    return str(path).replace("'", "''")


def _csv_col_spec(columns: Sequence[tuple[str, str]]) -> str:
    return "{" + ", ".join(f"'{name}': '{dtype}'" for name, dtype in columns) + "}"


def _write_partition_atomic(
    target: pathlib.Path,
    columns: Sequence[tuple[str, str]],
    rows: list[tuple[object, ...]],
) -> None:
    """Merge `rows` with existing Parquet at `target` and swap atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    col_names = ", ".join(name for name, _ in columns)
    tmp_parquet = target.parent / f".part.{os.getpid()}.{uuid.uuid4().hex}.parquet.tmp"
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as stage_dir:
            csv_path = pathlib.Path(stage_dir) / "incoming.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(rows)
            incoming = (
                f"SELECT {col_names}, 1 AS _prio FROM read_csv('{_qpath(csv_path)}', "
                f"header=false, columns={_csv_col_spec(columns)})"
            )
            if target.is_file():
                combined = (
                    f"SELECT {col_names}, 0 AS _prio FROM read_parquet('{_qpath(target)}') "
                    f"UNION ALL {incoming}"
                )
            else:
                combined = incoming
            sql = (
                f"COPY (SELECT {col_names} FROM ({combined}) "
                "QUALIFY row_number() OVER (PARTITION BY entity_id, timestamp_utc "
                "ORDER BY CASE WHEN quality = 'reconciled' THEN 1 ELSE 0 END DESC, _prio DESC) = 1 "
                "ORDER BY entity_id, timestamp_utc) "
                f"TO '{_qpath(tmp_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            with duckdb.connect(":memory:") as con:
                con.execute(sql)
        os.replace(tmp_parquet, target)
    except Exception:
        tmp_parquet.unlink(missing_ok=True)
        raise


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
