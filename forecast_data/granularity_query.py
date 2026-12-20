from __future__ import annotations

from collections.abc import Sequence

from forecast_data.granularity_traces import (
    MIN_PRIVATE_ACTIVE_ENTITIES,
    TRACE_STEP_SECONDS,
    TraceNumber,
    pack_temp_base_traces,
    query_entity_traces_on_con,
)
from forecast_data.hygiene import wrap_guarded_5m_sql
from forecast_data.models import INTERVAL_SECONDS, SourceSpec
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.storage.query_helpers import in_placeholders
from forecast_data.volatility import aggregate_level_sql, embedded_entity_ids
from forecast_data.volatility_models import (
    DIURNAL_MIN_SPAN,
    ENTITY_CHUNK_SIZE,
    LevelSummaryQuery,
    LevelSummaryResult,
    SeriesVolatilityRow,
    summarize_level_rows,
)
from forecast_data.volatility_sql import QueryCon, load_hour_map, summarize_temp_base

WindowMap = dict[str, dict[str, LevelSummaryResult]]
TraceMap = dict[str, dict[str, list[TraceNumber]]]


def _make_result(
    spec: SourceSpec, level: str, start_utc: int, end_utc: int, rows: list[SeriesVolatilityRow]
) -> LevelSummaryResult:
    rows.sort(key=lambda r: r.key)
    return LevelSummaryResult(
        spec.source_id, level, start_utc, end_utc, spec.timezone,
        bool(spec.hygiene.guards_for_level(level)), summarize_level_rows(rows, level=level), tuple(rows),
    )


def _summarize_vol_base_windows(
    con: QueryCon, spec: SourceSpec, level: str, win_bounds: dict[str, tuple[int, int]],
    *, min_active: int, trace_count: int,
) -> tuple[dict[str, LevelSummaryResult], dict[str, list[TraceNumber]]]:
    t_start, t_end = win_bounds["30d"]
    s7, e7 = win_bounds["7d"]
    traces = pack_temp_base_traces(con, t_start, trace_count, min_active=min_active)
    rows_30 = summarize_temp_base(
        con, start_utc=t_start, end_utc=t_end, include_diurnal=(t_end - t_start) >= DIURNAL_MIN_SPAN,
        labels={}, embedded=set(),
    )
    con.execute("DELETE FROM _vol_base WHERE timestamp_utc < ?", [s7])
    rows_7 = summarize_temp_base(
        con, start_utc=s7, end_utc=e7, include_diurnal=(e7 - s7) >= DIURNAL_MIN_SPAN,
        labels={}, embedded=set(),
    )
    con.execute("DROP TABLE IF EXISTS _vol_base")
    return {"30d": _make_result(spec, level, t_start, t_end, rows_30), "7d": _make_result(spec, level, s7, e7, rows_7)}, traces


def _query_fleet_levels(
    con: QueryCon, spec: SourceSpec, levels: Sequence[str], win_bounds: dict[str, tuple[int, int]],
    scan_start: int, trace_count: int,
) -> tuple[WindowMap, TraceMap]:
    t_start, t_end = win_bounds["30d"]
    min_active = 0 if spec.allow_public_entity_ids else MIN_PRIVATE_ACTIVE_ENTITIES
    con.execute(
        "CREATE TEMP TABLE _fleet_5m AS SELECT timestamp_utc, "
        "SUM(load_kw) FILTER (WHERE NOT is_missing) AS sum_kw, "
        "AVG(load_kw) FILTER (WHERE NOT is_missing) AS avg_kw, "
        "COUNT(*) FILTER (WHERE NOT is_missing) AS active_entities "
        "FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? GROUP BY timestamp_utc",
        [spec.source_id, scan_start, t_end],
    )
    by_win: WindowMap = {"30d": {}, "7d": {}}
    traces: TraceMap = {}
    for lvl in levels:
        val_col = "avg_kw" if lvl == "per_active_mean" else "sum_kw"
        inner = f"SELECT timestamp_utc, '{lvl}' AS group_key, {val_col} AS load_kw, active_entities FROM _fleet_5m"
        sql, params = wrap_guarded_5m_sql(
            inner, [], spec.hygiene.guards_for_level(lvl), t_start, t_end, include_group_key=True, interval_seconds=INTERVAL_SECONDS
        )
        con.execute(f"CREATE OR REPLACE TEMP TABLE _vol_base AS ({sql})", params)
        res_map, tr = _summarize_vol_base_windows(con, spec, lvl, win_bounds, min_active=min_active, trace_count=trace_count)
        by_win["30d"][lvl], by_win["7d"][lvl], traces[lvl] = res_map["30d"], res_map["7d"], tr
    return by_win, traces


def _query_entity_level(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, win_bounds: dict[str, tuple[int, int]], trace_count: int
) -> tuple[dict[str, LevelSummaryResult], dict[str, list[TraceNumber]]]:
    t_start, t_end = win_bounds["30d"]
    s7, e7 = win_bounds["7d"]
    traces = query_entity_traces_on_con(con, spec, t_start, t_end, trace_count)
    labels = {e.entity_id: e.name for e in store.read_entities(spec.source_id)}
    emb_30, emb_7 = embedded_entity_ids(store, spec, t_start, t_end), embedded_entity_ids(store, spec, s7, e7)
    ids = [
        str(r[0]) for r in con.execute(
            "SELECT DISTINCT entity_id FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? ORDER BY entity_id",
            [spec.source_id, t_start, t_end],
        ).fetchall()
    ]
    rows_30: list[SeriesVolatilityRow] = []
    rows_7: list[SeriesVolatilityRow] = []
    for i in range(0, len(ids), ENTITY_CHUNK_SIZE):
        chunk = ids[i:i + ENTITY_CHUNK_SIZE]
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _vol_base AS SELECT timestamp_utc, entity_id AS group_key, "
            f"CASE WHEN is_missing THEN NULL ELSE load_kw END AS load_kw, CASE WHEN is_missing THEN 0 ELSE 1 END AS active_entities "
            f"FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? AND entity_id IN ({in_placeholders(chunk)})",
            [spec.source_id, t_start, t_end, *chunk],
        )
        rows_30.extend(summarize_temp_base(con, start_utc=t_start, end_utc=t_end, include_diurnal=(t_end - t_start) >= DIURNAL_MIN_SPAN, labels=labels, embedded=emb_30))
        con.execute("DELETE FROM _vol_base WHERE timestamp_utc < ?", [s7])
        rows_7.extend(summarize_temp_base(con, start_utc=s7, end_utc=e7, include_diurnal=(e7 - s7) >= DIURNAL_MIN_SPAN, labels=labels, embedded=emb_7))
        con.execute("DROP TABLE IF EXISTS _vol_base")
    return {"30d": _make_result(spec, "entity", t_start, t_end, rows_30), "7d": _make_result(spec, "entity", s7, e7, rows_7)}, traces


def _query_hierarchy_levels(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, levels: Sequence[str],
    win_bounds: dict[str, tuple[int, int]], scan_start: int, trace_count: int,
) -> tuple[WindowMap, TraceMap]:
    t_start, t_end = win_bounds["30d"]
    min_active = 0 if spec.allow_public_entity_ids else MIN_PRIVATE_ACTIVE_ENTITIES
    con.execute(
        "CREATE TEMP TABLE _snap_obs AS SELECT timestamp_utc, source, entity_id, load_kw, is_missing "
        "FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ?",
        [spec.source_id, scan_start, t_end],
    )
    con.execute("CREATE OR REPLACE VIEW v_observations AS SELECT * FROM _snap_obs")
    by_win: WindowMap = {"30d": {}, "7d": {}}
    traces: TraceMap = {}
    q30 = LevelSummaryQuery(spec.source_id, tuple(levels), t_start, t_end)
    for lvl in levels:
        if lvl == "entity":
            res_map, tr = _query_entity_level(con, store, spec, win_bounds, trace_count)
        else:
            sql, params = aggregate_level_sql(con, store, spec, q30, lvl)
            con.execute(f"CREATE OR REPLACE TEMP TABLE _vol_base AS ({sql})", params)
            res_map, tr = _summarize_vol_base_windows(con, spec, lvl, win_bounds, min_active=min_active, trace_count=trace_count)
        by_win["30d"][lvl], by_win["7d"][lvl], traces[lvl] = res_map["30d"], res_map["7d"], tr
    return by_win, traces


def query_source_granularity(
    store: DuckDbParquetStore, spec: SourceSpec, levels: Sequence[str], win_bounds: dict[str, tuple[int, int]]
) -> tuple[WindowMap, TraceMap]:
    t_start, t_end = win_bounds["30d"]
    if t_end <= t_start or not levels:
        return {"30d": {}, "7d": {}}, {lvl: {} for lvl in levels}
    max_pad = max((spec.hygiene.series_scan_padding_seconds(lvl) for lvl in levels), default=0)
    scan_start = max(0, t_start - max_pad)
    trace_count = max(1, (t_end - t_start) // TRACE_STEP_SECONDS)
    with store.open_query_connection(
        source=spec.source_id, start_utc=scan_start, end_utc=t_end, include_covariates=False, include_dimensions=False
    ) as con:
        if (t_end - t_start) >= DIURNAL_MIN_SPAN:
            load_hour_map(con, spec.timezone, t_start, t_end)
        if not spec.hierarchy_levels and not spec.allow_public_entity_ids:
            return _query_fleet_levels(con, spec, levels, win_bounds, scan_start, trace_count)
        return _query_hierarchy_levels(con, store, spec, levels, win_bounds, scan_start, trace_count)
