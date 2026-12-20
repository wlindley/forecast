from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from forecast_data.models import SourceSpec
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.volatility import aggregate_level_sql
from forecast_data.volatility_models import LevelSummaryQuery
from forecast_data.volatility_sql import QueryCon

TRACE_STEP_SECONDS = 3600
MIN_PRIVATE_ACTIVE_ENTITIES = 5
TraceNumber = int | float | None


def round_trace_value(value: object) -> TraceNumber:
    if value is None or isinstance(value, bool):
        return None
    num = float(value)  # type: ignore[arg-type]
    if not math.isfinite(num):
        return None
    mag = abs(num)
    if mag >= 100.0:
        return int(round(num))
    return round(num, 1) if mag >= 10.0 else round(num, 2)


def _pack_trace_rows(rows: Sequence[tuple[Any, ...]], count: int) -> dict[str, list[TraceNumber]]:
    packed: dict[str, list[TraceNumber]] = {}
    for raw_key, raw_idx, raw_val in rows:
        idx = int(raw_idx)
        if idx < 0 or idx >= count:
            continue
        rounded = round_trace_value(raw_val)
        if rounded is None:
            continue
        key = str(raw_key)
        series = packed.get(key)
        if series is None:
            series = [None] * count
            packed[key] = series
        series[idx] = rounded
    return dict(sorted(packed.items()))


def pack_temp_base_traces(
    con: QueryCon, start_utc: int, count: int, *, min_active: int
) -> dict[str, list[TraceNumber]]:
    rows = con.execute(
        "SELECT group_key, ((timestamp_utc - ?) // ?) AS idx, "
        "AVG(load_kw) FILTER (WHERE load_kw IS NOT NULL AND active_entities >= ?) "
        "FROM _vol_base GROUP BY group_key, idx",
        [start_utc, TRACE_STEP_SECONDS, min_active],
    ).fetchall()
    return _pack_trace_rows(rows, count)


def query_entity_traces_on_con(
    con: QueryCon, spec: SourceSpec, start_utc: int, end_utc: int, count: int
) -> dict[str, list[TraceNumber]]:
    if not spec.allow_public_entity_ids:
        raise ValueError(f"Public entity traces are forbidden for source {spec.source_id!r}")
    rows = con.execute(
        "SELECT entity_id, ((timestamp_utc - ?) // ?) AS idx, "
        "AVG(load_kw) FILTER (WHERE NOT is_missing) "
        "FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
        "GROUP BY entity_id, idx",
        [start_utc, TRACE_STEP_SECONDS, spec.source_id, start_utc, end_utc],
    ).fetchall()
    return _pack_trace_rows(rows, count)


def _query_aggregate_traces(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, level: str,
    start_utc: int, end_utc: int, count: int,
) -> dict[str, list[TraceNumber]]:
    q = LevelSummaryQuery(spec.source_id, (level,), start_utc, end_utc)
    base_sql, base_params = aggregate_level_sql(con, store, spec, q, level)
    min_active = 0 if spec.allow_public_entity_ids else MIN_PRIVATE_ACTIVE_ENTITIES
    rows = con.execute(
        f"WITH base AS ({base_sql}) "
        "SELECT group_key, ((timestamp_utc - ?) // ?) AS idx, "
        "AVG(load_kw) FILTER (WHERE load_kw IS NOT NULL AND active_entities >= ?) "
        "FROM base GROUP BY group_key, idx",
        [*base_params, start_utc, TRACE_STEP_SECONDS, min_active],
    ).fetchall()
    return _pack_trace_rows(rows, count)


def query_level_hourly_traces(
    store: DuckDbParquetStore, spec: SourceSpec, levels: Sequence[str], start_utc: int, end_utc: int
) -> dict[str, dict[str, list[TraceNumber]]]:
    if end_utc <= start_utc or not levels:
        return {lvl: {} for lvl in levels}
    count = max(1, (end_utc - start_utc) // TRACE_STEP_SECONDS)
    max_pad = max((spec.hygiene.series_scan_padding_seconds(lvl) for lvl in levels), default=0)
    out: dict[str, dict[str, list[TraceNumber]]] = {}
    with store.open_query_connection(
        source=spec.source_id, start_utc=max(0, start_utc - max_pad), end_utc=end_utc,
        include_covariates=False, include_dimensions=False,
    ) as con:
        for lvl in levels:
            if lvl == "entity":
                out[lvl] = query_entity_traces_on_con(con, spec, start_utc, end_utc, count)
            else:
                out[lvl] = _query_aggregate_traces(con, store, spec, lvl, start_utc, end_utc, count)
    return out
