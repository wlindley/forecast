from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import cast

import duckdb

from forecast_data import (
    INTERVAL_SECONDS,
    DuckDbParquetStore,
    ResolvedHierarchySpan,
    RollupAgg,
    SourceSpec,
    hier_join_clauses,
    query_cohort_size,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
    wrap_guarded_5m_sql,
)
from forecasting.base import ContextLoader, history_window_bounds
from forecasting.canonical import canonical_target_by_id
from forecasting.models import CovariatePoint, ForecastContext, HistoryPoint, HistorySpec, SeriesHistory, SeriesRef


def _resolve_normalize_flag(ref: SeriesRef, spec: SourceSpec) -> bool:
    target = canonical_target_by_id(ref.canonical_id)
    if target is not None and target.normalize_by_active_entities is not None:
        return target.normalize_by_active_entities
    return spec.default_normalize_by_active_entities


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


def _obs_scan_start(spec: SourceSpec, level: str, start_utc: int) -> int:
    return max(0, start_utc - spec.hygiene.series_scan_padding_seconds(level))


def _target_obs_sql(
    spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan]
) -> tuple[str, list[object]]:
    scan_start = _obs_scan_start(spec, ref.level, start_utc)
    inner, params = _scoped_rows_sql(
        "v_observations", "o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing",
        spec, ref, scan_start, end_utc, hier_spans=hier_spans,
    )
    agg = "AVG(load_kw)" if ref.level == "per_active_mean" else "SUM(load_kw)"
    agg_sql = (
        f"SELECT timestamp_utc, {agg} FILTER (WHERE NOT is_missing) AS load_kw, "
        f"COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_entities FROM ({inner}) "
        "GROUP BY timestamp_utc"
    )
    guards = spec.hygiene.guards_for_level(ref.level)
    guarded_sql, guarded_params = wrap_guarded_5m_sql(
        agg_sql, params, guards, start_utc, end_utc, include_group_key=False, interval_seconds=INTERVAL_SECONDS
    )
    return f"{guarded_sql} ORDER BY timestamp_utc", guarded_params


def _batch_hier_obs_sql(
    spec: SourceSpec, level: str, start_utc: int, end_utc: int, hier_spans: Sequence[ResolvedHierarchySpan],
) -> tuple[str, list[object]]:
    if not hier_spans:
        return "SELECT 0 AS timestamp_utc, '' AS group_key, NULL AS load_kw, 0 AS active_entities WHERE FALSE", []
    scan_start = _obs_scan_start(spec, level, start_utc)
    join_sql, ent_where, ent_params = hier_join_clauses(hier_spans, scan_start, end_utc, keyed=True)
    agg_sql = (
        "SELECT o.timestamp_utc, h.group_key, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing) AS load_kw, "
        "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) AS active_entities "
        f"FROM v_observations o {join_sql} "
        f"WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? {ent_where}"
        "GROUP BY o.timestamp_utc, h.group_key"
    )
    params: list[object] = [spec.source_id, scan_start, end_utc, *ent_params]
    guards = spec.hygiene.guards_for_level(level)
    guarded_sql, guarded_params = wrap_guarded_5m_sql(
        agg_sql, params, guards, start_utc, end_utc, include_group_key=True, interval_seconds=INTERVAL_SECONDS,
    )
    return f"{guarded_sql} ORDER BY group_key, timestamp_utc", guarded_params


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
        return tuple(
            HistoryPoint(int(r[0]), None, 0) if r[1] is None else HistoryPoint(int(r[0]), float(r[1]), int(r[2]))
            for r in rows
        )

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
        obs_scan_start = _obs_scan_start(spec, resolved.level, start_utc)
        child_lb = history_spec.effective_children_lookback_seconds
        win_start = (
            min(obs_scan_start, history_window_bounds(as_of_utc, child_lb)[0])
            if (history_spec.include_children and resolved.level != "entity" and child_lb > 0)
            else obs_scan_start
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
        return ForecastContext(resolved, as_of_utc, spec.timezone, target, children, cohort_size, _resolve_normalize_flag(resolved, spec))

    def _load_one_on_con(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, resolved: SeriesRef,
        as_of_utc: int, start_utc: int, end_utc: int, win_start: int, history_spec: HistorySpec,
    ) -> ForecastContext:
        spans = self._prepare_hier_spans(con, spec, resolved, win_start, end_utc)
        points = self._query_points(con, spec, resolved, start_utc, end_utc, spans)
        covs = self._query_covariates(con, spec, resolved, history_spec.covariates, start_utc, end_utc, spans)
        children = self._query_children(con, spec, resolved, as_of_utc, history_spec, spans)
        cohort_size = _cohort_size(con, resolved)
        target = SeriesHistory(resolved, start_utc, as_of_utc, points, covariates=covs)
        return ForecastContext(resolved, as_of_utc, spec.timezone, target, children, cohort_size, _resolve_normalize_flag(resolved, spec))

    def _load_keyed_level_batch(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, refs: Sequence[SeriesRef],
        as_of_utc: int, start_utc: int, end_utc: int, win_start: int,
    ) -> dict[SeriesRef, ForecastContext]:
        level = refs[0].level
        keys = tuple(r.key for r in refs if r.key is not None)
        by_key: dict[str, list[HistoryPoint]] = {k: [] for k in keys}
        if start_utc < end_utc and keys:
            spans = self._store.prepare_hierarchy_map(
                con, spec.source_id, level, tz=spec.timezone, start_utc=win_start, end_utc=end_utc, keys=keys,
            )
            sql, params = _batch_hier_obs_sql(spec, level, start_utc, end_utc, spans)
            for row in con.execute(sql, params).fetchall():
                pt = HistoryPoint(int(row[0]), None, 0) if row[2] is None else HistoryPoint(int(row[0]), float(row[2]), int(row[3]))
                by_key.setdefault(str(row[1]), []).append(pt)
        return {
            ref: ForecastContext(
                ref, as_of_utc, spec.timezone,
                SeriesHistory(ref, start_utc, as_of_utc, tuple(by_key.get(ref.key or "", ()))),
                normalize_by_active_entities=_resolve_normalize_flag(ref, spec),
            )
            for ref in refs
        }

    def _load_source_batch(
        self, spec: SourceSpec, refs: Sequence[SeriesRef], as_of_utc: int, history_spec: HistorySpec,
    ) -> dict[SeriesRef, ForecastContext]:
        for cov in history_spec.covariates:
            if cov not in spec.covariate_map:
                raise ValueError(f"Unsupported covariate {cov!r} for source {spec.source_id!r}")
        start_utc, end_utc = history_window_bounds(as_of_utc, history_spec.lookback_seconds)
        child_lb = history_spec.effective_children_lookback_seconds
        win_start = min(_obs_scan_start(spec, r.level, start_utc) for r in refs)
        if history_spec.include_children and child_lb > 0 and any(r.level != "entity" for r in refs):
            win_start = min(win_start, history_window_bounds(as_of_utc, child_lb)[0])
        can_batch_hier = not history_spec.covariates and not history_spec.include_children
        by_level: dict[str, list[SeriesRef]] = defaultdict(list)
        for ref in refs:
            by_level[ref.level].append(ref)
        out: dict[SeriesRef, ForecastContext] = {}
        with self._store.open_query_connection(
            source=spec.source_id, start_utc=win_start, end_utc=end_utc,
            include_covariates=bool(history_spec.covariates),
            include_dimensions=any(r.level == "fixed_cohort" for r in refs),
        ) as raw_con:
            con = cast(duckdb.DuckDBPyConnection, raw_con)
            for level, group in by_level.items():
                is_keyed = level in spec.hierarchy_level_map and spec.hierarchy_level_map[level].default_key is None
                if can_batch_hier and is_keyed and len(group) > 1:
                    out.update(self._load_keyed_level_batch(con, spec, group, as_of_utc, start_utc, end_utc, win_start))
                else:
                    for ref in group:
                        out[ref] = self._load_one_on_con(con, spec, ref, as_of_utc, start_utc, end_utc, win_start, history_spec)
        return out

    def load_contexts_batch(
        self, series_list: Sequence[SeriesRef], as_of_utc: int, history_spec: HistorySpec,
    ) -> dict[SeriesRef, ForecastContext]:
        if not isinstance(history_spec, HistorySpec):
            raise TypeError(f"history_spec must be HistorySpec, got {type(history_spec).__name__}")
        grouped: dict[str, list[SeriesRef]] = defaultdict(list)
        seen: set[SeriesRef] = set()
        for ref in series_list:
            resolved = self.resolve_series(ref)
            if resolved not in seen:
                seen.add(resolved)
                grouped[resolved.source].append(resolved)
        out: dict[SeriesRef, ForecastContext] = {}
        for source_id, refs in grouped.items():
            out.update(self._load_source_batch(self._get_spec(source_id), refs, as_of_utc, history_spec))
        return out

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        resolved = self.resolve_series(series)
        validate_5m_timestamp(target_utc)
        spec = self._get_spec(resolved.source)
        end_utc = target_utc + INTERVAL_SECONDS
        scan_start = _obs_scan_start(spec, resolved.level, target_utc)
        with self._store.open_query_connection(
            source=spec.source_id, start_utc=scan_start, end_utc=end_utc,
            include_covariates=False, include_dimensions=(resolved.level == "fixed_cohort"),
        ) as raw_con:
            con = cast(duckdb.DuckDBPyConnection, raw_con)
            spans = self._prepare_hier_spans(con, spec, resolved, scan_start, end_utc)
            pts = self._query_points(con, spec, resolved, target_utc, end_utc, spans)
        return pts[0] if pts else None
