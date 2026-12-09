"""Source-agnostic DuckDB/Parquet + SQLite `ContextLoader` implementation.

User docs:
    Construct `DuckDbContextLoader(store, specs)` with a `DuckDbParquetStore`
    and active `SourceSpec`s (e.g. `default_source_specs()`) to resolve series,
    list available series at any level, load leak-free point-in-time
    `ForecastContext`s, and fetch realized `HistoryPoint` actuals.

Maintainer docs:
    Depends only on `DuckDbParquetStore`, `forecast_data.models`,
    `forecasting.models`, `forecasting.base`, `duckdb`, and Python stdlib
    (zero concrete source imports). Uses `timestamp_utc >= start AND
    timestamp_utc < as_of_utc + 300` so lookahead leakage is structurally
    impossible, and preserves raw `None` on all-missing slots.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import cast

import duckdb

from forecast_data.models import (
    INTERVAL_SECONDS,
    RollupAgg,
    SourceSpec,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore,
    ResolvedHierarchySpan,
    hier_join_clauses,
    query_cohort_size,
)
from forecasting.base import ContextLoader, history_window_bounds
from forecasting.models import CovariatePoint, ForecastContext, HistoryPoint, HistorySpec, SeriesHistory, SeriesRef


def _scoped_rows_sql(
    table: str, cols: str, spec: SourceSpec, ref: SeriesRef,
    start_utc: int, end_utc: int, *, cov_name: str | None = None,
    hier_spans: Sequence[ResolvedHierarchySpan] = (),
) -> tuple[str, list[object]]:
    name_clause = " AND o.name = ?" if cov_name is not None else ""
    base = [spec.source_id, cov_name, start_utc, end_utc] if cov_name is not None else [spec.source_id, start_utc, end_utc]
    where = f"WHERE o.source = ?{name_clause} AND o.timestamp_utc >= ? AND o.timestamp_utc < ?"
    if ref.level == "entity":
        assert ref.key is not None
        return f"SELECT {cols} FROM {table} o {where} AND o.entity_id = ?", [*base, ref.key]
    if ref.level == "fixed_cohort":
        assert ref.cohort_before_utc is not None
        return (
            f"SELECT {cols} FROM {table} o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            f"{where} AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ?"
        ), [*base, ref.cohort_before_utc]
    if ref.level in ("fleet_total", "per_active_mean"):
        return f"SELECT {cols} FROM {table} o {where}", base
    if not hier_spans:
        return f"SELECT {cols} FROM {table} o WHERE FALSE", []
    keyed = spec.hierarchy_level_map[ref.level].default_key is None
    join_sql, ent_where, ent_params = hier_join_clauses(hier_spans, start_utc, end_utc, keyed=keyed)
    return f"SELECT {cols} FROM {table} o {join_sql} {where} {ent_where}", [*base, *ent_params]


def _target_obs_sql(
    spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan]
) -> tuple[str, list[object]]:
    inner, params = _scoped_rows_sql(
        "v_observations", "o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing",
        spec, ref, start_utc, end_utc, hier_spans=hier_spans,
    )
    agg = "AVG(load_kw)" if ref.level == "per_active_mean" else "SUM(load_kw)"
    return (
        f"SELECT timestamp_utc, {agg} FILTER (WHERE NOT is_missing), "
        f"COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM ({inner}) "
        "GROUP BY timestamp_utc ORDER BY timestamp_utc"
    ), params


def _target_cov_sql(
    spec: SourceSpec, ref: SeriesRef, cov_name: str, agg: str, start_utc: int, end_utc: int,
    hier_spans: Sequence[ResolvedHierarchySpan],
) -> tuple[str, list[object]]:
    inner, params = _scoped_rows_sql(
        "v_covariates", "o.timestamp_utc, o.entity_id, o.value",
        spec, ref, start_utc, end_utc, cov_name=cov_name, hier_spans=hier_spans,
    )
    return f"SELECT timestamp_utc, {agg}(value) FROM ({inner}) GROUP BY timestamp_utc ORDER BY timestamp_utc", params


def _child_obs_sql(
    spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan]
) -> tuple[str, list[object]]:
    inner, params = _scoped_rows_sql(
        "v_observations", "o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing",
        spec, ref, start_utc, end_utc, hier_spans=hier_spans,
    )
    return (
        "SELECT entity_id, timestamp_utc, SUM(load_kw) FILTER (WHERE NOT is_missing), "
        f"COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM ({inner}) "
        "GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc"
    ), params


def _child_cov_sql(
    spec: SourceSpec, ref: SeriesRef, cov_name: str, start_utc: int, end_utc: int,
    hier_spans: Sequence[ResolvedHierarchySpan],
) -> tuple[str, list[object]]:
    inner, params = _scoped_rows_sql(
        "v_covariates", "o.timestamp_utc, o.entity_id, o.value",
        spec, ref, start_utc, end_utc, cov_name=cov_name, hier_spans=hier_spans,
    )
    return f"SELECT entity_id, timestamp_utc, AVG(value) FROM ({inner}) GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc", params


def _cohort_size(con: duckdb.DuckDBPyConnection, ref: SeriesRef) -> int | None:
    if ref.level != "fixed_cohort":
        return None
    assert ref.cohort_before_utc is not None
    return query_cohort_size(con, ref.source, ref.cohort_before_utc)


class DuckDbContextLoader(ContextLoader):
    """Point-in-time `ContextLoader` querying unified DuckDB views over Parquet + SQLite."""

    def __init__(self, store: DuckDbParquetStore, specs: Sequence[SourceSpec]) -> None:
        if not specs:
            raise ValueError("At least one SourceSpec is required")
        self._store = store
        self._specs: dict[str, SourceSpec] = {}
        for spec in specs:
            if spec.source_id in self._specs:
                raise ValueError(f"Duplicate SourceSpec: {spec.source_id!r}")
            self._specs[spec.source_id] = spec

    def _get_spec(self, source: str) -> SourceSpec:
        validate_source_id(source)
        if source not in self._specs:
            raise ValueError(f"Unsupported source: {source!r}")
        return self._specs[source]

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        if not isinstance(ref, SeriesRef):
            raise TypeError(f"ref must be SeriesRef, got {type(ref).__name__}")
        spec = self._get_spec(ref.source)
        if ref.level not in spec.valid_levels:
            raise ValueError(f"Unsupported level {ref.level!r} for source {spec.source_id!r}")
        if ref.level in spec.hierarchy_level_map and ref.key is None:
            default_key = spec.hierarchy_level_map[ref.level].default_key
            if default_key is None:
                raise ValueError(f"Level {ref.level!r} for source {spec.source_id!r} requires a key")
            return SeriesRef(ref.source, ref.level, key=default_key)
        return ref

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        spec = self._get_spec(source)
        validate_identifier(level, "level")
        if level not in spec.valid_levels:
            raise ValueError(f"Unsupported level {level!r} for source {source!r}")
        if level == "fixed_cohort":
            if cohort_before_utc is None:
                raise ValueError("cohort_before_utc is required for fixed_cohort")
            return (SeriesRef(source, level, cohort_before_utc=cohort_before_utc),)
        if cohort_before_utc is not None:
            raise ValueError(f"cohort_before_utc is only valid for fixed_cohort, got {level!r}")
        if level in ("fleet_total", "per_active_mean"):
            return (SeriesRef(source, level),)
        if level == "entity":
            return tuple(SeriesRef(source, level, key=e.entity_id) for e in self._store.read_entities(source))
        keys = sorted({
            h.group_key
            for h in self._store.read_entity_hierarchy(source, level=level)
            if h.include_in_parent_rollup
        })
        return tuple(SeriesRef(source, level, key=k) for k in keys)

    def _prepare_hier_spans(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int
    ) -> tuple[ResolvedHierarchySpan, ...]:
        if ref.level not in spec.hierarchy_level_map:
            return ()
        assert ref.key is not None
        return self._store.prepare_hierarchy_map(
            con, spec.source_id, ref.level, tz=spec.timezone, start_utc=start_utc, end_utc=end_utc, keys=(ref.key,),
        )

    def _query_points(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef,
        start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan],
    ) -> tuple[HistoryPoint, ...]:
        if start_utc >= end_utc:
            return ()
        sql, params = _target_obs_sql(spec, ref, start_utc, end_utc, hier_spans)
        rows = con.execute(sql, params).fetchall()
        return tuple(HistoryPoint(int(r[0]), None if r[1] is None else float(r[1]), int(r[2])) for r in rows)

    def _query_covariates(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef,
        names: tuple[str, ...], start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan],
    ) -> tuple[tuple[str, tuple[CovariatePoint, ...]], ...]:
        if start_utc >= end_utc:
            return tuple((name, ()) for name in names)
        result: list[tuple[str, tuple[CovariatePoint, ...]]] = []
        for name in names:
            cov_spec = spec.covariate_map[name]
            agg = "AVG" if (cov_spec.rollup == RollupAgg.AVG or ref.level == "per_active_mean") else "SUM"
            sql, params = _target_cov_sql(spec, ref, name, agg, start_utc, end_utc, hier_spans)
            rows = con.execute(sql, params).fetchall()
            result.append((name, tuple(CovariatePoint(int(r[0]), float(r[1])) for r in rows if r[1] is not None)))
        return tuple(result)

    def _query_children(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef,
        as_of_utc: int, history_spec: HistorySpec, hier_spans: Sequence[ResolvedHierarchySpan],
    ) -> tuple[SeriesHistory, ...]:
        child_lb = history_spec.effective_children_lookback_seconds
        if not history_spec.include_children or ref.level == "entity" or child_lb == 0:
            return ()
        c_start, c_end = history_window_bounds(as_of_utc, child_lb)
        obs_by_ent: dict[str, list[HistoryPoint]] = defaultdict(list)
        sql, params = _child_obs_sql(spec, ref, c_start, c_end, hier_spans)
        for r in con.execute(sql, params).fetchall():
            obs_by_ent[str(r[0])].append(HistoryPoint(int(r[1]), None if r[2] is None else float(r[2]), int(r[3])))
        cov_by_ent: dict[str, dict[str, list[CovariatePoint]]] = {}
        for cov_name in history_spec.covariates:
            c_sql, c_params = _child_cov_sql(spec, ref, cov_name, c_start, c_end, hier_spans)
            for r in con.execute(c_sql, c_params).fetchall():
                if r[2] is not None:
                    cov_by_ent.setdefault(str(r[0]), {}).setdefault(cov_name, []).append(CovariatePoint(int(r[1]), float(r[2])))
        entity_ids = sorted(set(obs_by_ent) | set(cov_by_ent))
        return tuple(
            SeriesHistory(
                SeriesRef(spec.source_id, "entity", key=eid), c_start, as_of_utc,
                tuple(obs_by_ent.get(eid, ())),
                covariates=tuple((n, tuple(cov_by_ent.get(eid, {}).get(n, ()))) for n in history_spec.covariates),
            )
            for eid in entity_ids
        )

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
        if not isinstance(history_spec, HistorySpec):
            raise TypeError(f"history_spec must be HistorySpec, got {type(history_spec).__name__}")
        resolved = self.resolve_series(series)
        spec = self._get_spec(resolved.source)
        for cov in history_spec.covariates:
            if cov not in spec.covariate_map:
                raise ValueError(f"Unsupported covariate {cov!r} for source {spec.source_id!r}")
        start_utc, end_utc = history_window_bounds(as_of_utc, history_spec.lookback_seconds)
        child_lb = history_spec.effective_children_lookback_seconds
        win_start = (
            min(start_utc, history_window_bounds(as_of_utc, child_lb)[0])
            if (history_spec.include_children and resolved.level != "entity" and child_lb > 0)
            else start_utc
        )
        with self._store.open_query_connection(
            source=spec.source_id, start_utc=win_start, end_utc=end_utc,
            include_covariates=bool(history_spec.covariates), include_dimensions=(resolved.level == "fixed_cohort"),
        ) as raw_con:
            con = cast(duckdb.DuckDBPyConnection, raw_con)
            spans = self._prepare_hier_spans(con, spec, resolved, win_start, end_utc)
            points = self._query_points(con, spec, resolved, start_utc, end_utc, spans)
            covs = self._query_covariates(con, spec, resolved, history_spec.covariates, start_utc, end_utc, spans)
            children = self._query_children(con, spec, resolved, as_of_utc, history_spec, spans)
            cohort_size = _cohort_size(con, resolved)
        target = SeriesHistory(resolved, start_utc, as_of_utc, points, covariates=covs)
        return ForecastContext(resolved, as_of_utc, spec.timezone, target, children=children, cohort_size=cohort_size)

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        resolved = self.resolve_series(series)
        validate_5m_timestamp(target_utc)
        spec = self._get_spec(resolved.source)
        end_utc = target_utc + INTERVAL_SECONDS
        with self._store.open_query_connection(
            source=spec.source_id, start_utc=target_utc, end_utc=end_utc,
            include_covariates=False, include_dimensions=(resolved.level == "fixed_cohort"),
        ) as raw_con:
            con = cast(duckdb.DuckDBPyConnection, raw_con)
            spans = self._prepare_hier_spans(con, spec, resolved, target_utc, end_utc)
            pts = self._query_points(con, spec, resolved, target_utc, end_utc, spans)
        return pts[0] if pts else None
