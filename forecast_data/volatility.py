from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_data.hygiene import wrap_guarded_5m_sql
from forecast_data.models import INTERVAL_SECONDS, SourceSpec
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.storage.query_helpers import hier_join_clauses, in_placeholders
from forecast_data.volatility_models import (
    DIURNAL_MIN_SPAN,
    ENTITY_CHUNK_SIZE,
    LevelSummaryQuery,
    LevelSummaryResult,
    SeriesVolatilityRow,
    summarize_level_rows,
)
from forecast_data.volatility_sql import QueryCon, load_hour_map, summarize_temp_base


def _embedded_entity_ids(store: DuckDbParquetStore, spec: SourceSpec, start_utc: int, end_utc: int) -> set[str]:
    if not spec.hierarchy_levels:
        return set()
    zone = ZoneInfo(spec.timezone)
    win_start = datetime.fromtimestamp(start_utc, tz=zone).date()
    win_end = datetime.fromtimestamp(end_utc - 1, tz=zone).date()
    seen: set[str] = set()
    included: set[str] = set()
    for e in store.read_entity_hierarchy(spec.source_id):
        if e.start_date > win_end or (e.end_date is not None and e.end_date < win_start):
            continue
        seen.add(e.entity_id)
        if e.include_in_parent_rollup:
            included.add(e.entity_id)
    return seen - included


def _aggregate_level_sql(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, query: LevelSummaryQuery, level: str
) -> tuple[str, list[object]]:
    scan_start = max(0, query.start_utc - spec.hygiene.series_scan_padding_seconds(level))
    agg = "AVG(o.load_kw)" if level == "per_active_mean" else "SUM(o.load_kw)"
    aggs = f"{agg} FILTER (WHERE NOT o.is_missing) AS load_kw, COUNT(*) FILTER (WHERE NOT o.is_missing) AS active_entities"
    where = "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
    base: list[object] = [spec.source_id, scan_start, query.end_utc]
    if level in ("fleet_total", "per_active_mean"):
        inner_sql, inner_params = f"SELECT o.timestamp_utc, '{level}' AS group_key, {aggs} FROM v_observations o {where}GROUP BY o.timestamp_utc", base
    elif level == "fixed_cohort":
        assert query.cohort_before_utc is not None
        inner_sql = (
            f"SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, {aggs} FROM v_observations o "
            f"JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            f"{where}AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        )
        inner_params = [*base, query.cohort_before_utc]
    else:
        spans = store.prepare_hierarchy_map(con, spec.source_id, level, tz=spec.timezone, start_utc=scan_start, end_utc=query.end_utc, keys=())
        if not spans:
            return "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS group_key, CAST(NULL AS DOUBLE) AS load_kw, CAST(0 AS BIGINT) AS active_entities WHERE FALSE", []
        join_sql, ent_where, ent_params = hier_join_clauses(spans, scan_start, query.end_utc, keyed=False)
        inner_sql = f"SELECT o.timestamp_utc, h.group_key, {aggs} FROM v_observations o {join_sql} {where}{ent_where}GROUP BY o.timestamp_utc, h.group_key"
        inner_params = [*base, *ent_params]
    guards = spec.hygiene.guards_for_level(level)
    return wrap_guarded_5m_sql(inner_sql, inner_params, guards, query.start_utc, query.end_utc, include_group_key=True, interval_seconds=INTERVAL_SECONDS)


def _compute_entity_rows(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, query: LevelSummaryQuery,
    *, include_diurnal: bool, chunk_size: int,
) -> list[SeriesVolatilityRow]:
    labels = {e.entity_id: e.name for e in store.read_entities(spec.source_id)}
    embedded = _embedded_entity_ids(store, spec, query.start_utc, query.end_utc)
    ids = [
        str(r[0]) for r in con.execute(
            "SELECT DISTINCT entity_id FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? ORDER BY entity_id",
            [spec.source_id, query.start_utc, query.end_utc],
        ).fetchall()
    ]
    rows: list[SeriesVolatilityRow] = []
    for i in range(0, len(ids), chunk_size):
        chunk = ids[i:i + chunk_size]
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _vol_base AS SELECT timestamp_utc, entity_id AS group_key, "
            f"CASE WHEN is_missing THEN NULL ELSE load_kw END AS load_kw, CASE WHEN is_missing THEN 0 ELSE 1 END AS active_entities "
            f"FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? AND entity_id IN ({in_placeholders(chunk)})",
            [spec.source_id, query.start_utc, query.end_utc, *chunk],
        )
        rows.extend(summarize_temp_base(con, start_utc=query.start_utc, end_utc=query.end_utc, include_diurnal=include_diurnal, labels=labels, embedded=embedded))
        con.execute("DROP TABLE IF EXISTS _vol_base")
    return rows


def _summarize_one_level(
    con: QueryCon, store: DuckDbParquetStore, spec: SourceSpec, query: LevelSummaryQuery,
    level: str, *, include_diurnal: bool, chunk_size: int,
) -> LevelSummaryResult:
    if level == "entity":
        rows = _compute_entity_rows(con, store, spec, query, include_diurnal=include_diurnal, chunk_size=chunk_size)
    else:
        sql, params = _aggregate_level_sql(con, store, spec, query, level)
        con.execute(f"CREATE OR REPLACE TEMP TABLE _vol_base AS ({sql})", params)
        rows = summarize_temp_base(con, start_utc=query.start_utc, end_utc=query.end_utc, include_diurnal=include_diurnal, labels={}, embedded=set())
        con.execute("DROP TABLE IF EXISTS _vol_base")
    rows.sort(key=lambda r: r.key)
    return LevelSummaryResult(
        spec.source_id, level, query.start_utc, query.end_utc, spec.timezone,
        bool(spec.hygiene.guards_for_level(level)), summarize_level_rows(rows, level=level), tuple(rows),
    )


def compute_level_summaries(
    store: DuckDbParquetStore, spec: SourceSpec, query: LevelSummaryQuery, *, entity_chunk_size: int = ENTITY_CHUNK_SIZE
) -> tuple[LevelSummaryResult, ...]:
    for lvl in query.levels:
        if lvl not in spec.valid_levels:
            raise ValueError(f"Unsupported level {lvl!r} for source {spec.source_id!r}")
        if lvl == "fixed_cohort" and query.cohort_before_utc is None:
            raise ValueError("cohort_before_utc is required for fixed_cohort level")
    max_pad = max((spec.hygiene.series_scan_padding_seconds(lvl) for lvl in query.levels), default=0)
    include_diurnal = (query.end_utc - query.start_utc) >= DIURNAL_MIN_SPAN
    with store.open_query_connection(
        source=spec.source_id, start_utc=max(0, query.start_utc - max_pad), end_utc=query.end_utc,
        include_covariates=False, include_dimensions=("fixed_cohort" in query.levels),
    ) as con:
        if include_diurnal:
            load_hour_map(con, spec.timezone, query.start_utc, query.end_utc)
        return tuple(
            _summarize_one_level(con, store, spec, query, lvl, include_diurnal=include_diurnal, chunk_size=entity_chunk_size)
            for lvl in query.levels
        )
