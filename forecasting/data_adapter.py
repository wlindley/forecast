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

import duckdb

from forecast_data.models import (
    INTERVAL_SECONDS,
    RollupAgg,
    SourceSpec,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecasting.base import history_window_bounds
from forecasting.models import CovariatePoint, ForecastContext, HistoryPoint, HistorySpec, SeriesHistory, SeriesRef


def _hier_join_sql(tz: str) -> str:
    tz_sql = tz.replace("'", "''")
    return (
        "JOIN v_entity_hierarchy h ON o.source = h.source AND o.entity_id = h.entity_id AND h.level = ? "
        f"AND CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE '{tz_sql}') AS DATE) >= CAST(h.start_date AS DATE) "
        f"AND (h.end_date IS NULL OR CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE '{tz_sql}') AS DATE) <= CAST(h.end_date AS DATE))"
    )


def _target_obs_sql(spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int) -> tuple[str, list[object]]:
    if ref.level == "entity":
        assert ref.key is not None
        return (
            "SELECT timestamp_utc, SUM(load_kw) FILTER (WHERE NOT is_missing), "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM v_observations "
            "WHERE source = ? AND entity_id = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY timestamp_utc ORDER BY timestamp_utc"
        ), [spec.source_id, ref.key, start_utc, end_utc]
    if ref.level == "fixed_cohort":
        assert ref.cohort_before_utc is not None
        return (
            "SELECT o.timestamp_utc, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing), "
            "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) "
            "FROM v_observations o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? "
            "GROUP BY o.timestamp_utc ORDER BY o.timestamp_utc"
        ), [spec.source_id, start_utc, end_utc, ref.cohort_before_utc]
    if ref.level in ("fleet_total", "per_active_mean"):
        agg = "AVG(load_kw)" if ref.level == "per_active_mean" else "SUM(load_kw)"
        return (
            f"SELECT timestamp_utc, {agg} FILTER (WHERE NOT is_missing), "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM v_observations "
            "WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY timestamp_utc ORDER BY timestamp_utc"
        ), [spec.source_id, start_utc, end_utc]
    assert ref.key is not None
    return (
        "SELECT timestamp_utc, SUM(load_kw) FILTER (WHERE NOT is_missing), "
        "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, h.group_key FROM v_observations o {_hier_join_sql(spec.timezone)} "
        "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.group_key ASC) = 1"
        ") WHERE group_key = ? GROUP BY timestamp_utc ORDER BY timestamp_utc"
    ), [ref.level, spec.source_id, start_utc, end_utc, ref.key]


def _target_cov_sql(
    spec: SourceSpec, ref: SeriesRef, cov_name: str, agg: str, start_utc: int, end_utc: int
) -> tuple[str, list[object]]:
    if ref.level == "entity":
        assert ref.key is not None
        return (
            f"SELECT timestamp_utc, {agg}(value) FROM v_covariates "
            "WHERE source = ? AND name = ? AND entity_id = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY timestamp_utc ORDER BY timestamp_utc"
        ), [spec.source_id, cov_name, ref.key, start_utc, end_utc]
    if ref.level == "fixed_cohort":
        assert ref.cohort_before_utc is not None
        return (
            f"SELECT o.timestamp_utc, {agg}(o.value) FROM v_covariates o "
            "JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? "
            "GROUP BY o.timestamp_utc ORDER BY o.timestamp_utc"
        ), [spec.source_id, cov_name, start_utc, end_utc, ref.cohort_before_utc]
    if ref.level in ("fleet_total", "per_active_mean"):
        return (
            f"SELECT timestamp_utc, {agg}(value) FROM v_covariates "
            "WHERE source = ? AND name = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY timestamp_utc ORDER BY timestamp_utc"
        ), [spec.source_id, cov_name, start_utc, end_utc]
    assert ref.key is not None
    return (
        f"SELECT timestamp_utc, {agg}(value) FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.value, h.group_key FROM v_covariates o {_hier_join_sql(spec.timezone)} "
        "WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.group_key ASC) = 1"
        ") WHERE group_key = ? GROUP BY timestamp_utc ORDER BY timestamp_utc"
    ), [ref.level, spec.source_id, cov_name, start_utc, end_utc, ref.key]


def _child_obs_sql(spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int) -> tuple[str, list[object]]:
    if ref.level == "fixed_cohort":
        assert ref.cohort_before_utc is not None
        return (
            "SELECT o.entity_id, o.timestamp_utc, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing), "
            "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) "
            "FROM v_observations o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? "
            "GROUP BY o.entity_id, o.timestamp_utc ORDER BY o.entity_id, o.timestamp_utc"
        ), [spec.source_id, start_utc, end_utc, ref.cohort_before_utc]
    if ref.level in ("fleet_total", "per_active_mean"):
        return (
            "SELECT entity_id, timestamp_utc, SUM(load_kw) FILTER (WHERE NOT is_missing), "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM v_observations "
            "WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc"
        ), [spec.source_id, start_utc, end_utc]
    assert ref.key is not None
    return (
        "SELECT entity_id, timestamp_utc, SUM(load_kw) FILTER (WHERE NOT is_missing), "
        "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, h.group_key FROM v_observations o {_hier_join_sql(spec.timezone)} "
        "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.group_key ASC) = 1"
        ") WHERE group_key = ? GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc"
    ), [ref.level, spec.source_id, start_utc, end_utc, ref.key]


def _child_cov_sql(spec: SourceSpec, ref: SeriesRef, cov_name: str, start_utc: int, end_utc: int) -> tuple[str, list[object]]:
    if ref.level == "fixed_cohort":
        assert ref.cohort_before_utc is not None
        return (
            "SELECT o.entity_id, o.timestamp_utc, AVG(o.value) FROM v_covariates o "
            "JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? "
            "GROUP BY o.entity_id, o.timestamp_utc ORDER BY o.entity_id, o.timestamp_utc"
        ), [spec.source_id, cov_name, start_utc, end_utc, ref.cohort_before_utc]
    if ref.level in ("fleet_total", "per_active_mean"):
        return (
            "SELECT entity_id, timestamp_utc, AVG(value) FROM v_covariates "
            "WHERE source = ? AND name = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            "GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc"
        ), [spec.source_id, cov_name, start_utc, end_utc]
    assert ref.key is not None
    return (
        "SELECT entity_id, timestamp_utc, AVG(value) FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.value, h.group_key FROM v_covariates o {_hier_join_sql(spec.timezone)} "
        "WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.group_key ASC) = 1"
        ") WHERE group_key = ? GROUP BY entity_id, timestamp_utc ORDER BY entity_id, timestamp_utc"
    ), [ref.level, spec.source_id, cov_name, start_utc, end_utc, ref.key]


def _query_cohort_size(con: duckdb.DuckDBPyConnection, ref: SeriesRef) -> int | None:
    if ref.level != "fixed_cohort":
        return None
    row = con.execute(
        "SELECT COUNT(entity_id) FROM v_entities WHERE source = ? AND first_seen_utc IS NOT NULL AND first_seen_utc < ?",
        [ref.source, ref.cohort_before_utc],
    ).fetchone()
    return 0 if row is None else int(row[0])


class DuckDbContextLoader:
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
        with self._store.open_query_connection() as con:
            if level == "entity":
                rows = con.execute("SELECT entity_id FROM v_entities WHERE source = ? ORDER BY entity_id", [source]).fetchall()
            else:
                rows = con.execute(
                    "SELECT DISTINCT group_key FROM v_entity_hierarchy "
                    "WHERE source = ? AND level = ? AND include_in_parent_rollup = 1 ORDER BY group_key",
                    [source, level],
                ).fetchall()
        return tuple(SeriesRef(source, level, key=str(r[0])) for r in rows)

    def _query_points(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef, start_utc: int, end_utc: int
    ) -> tuple[HistoryPoint, ...]:
        if start_utc >= end_utc:
            return ()
        sql, params = _target_obs_sql(spec, ref, start_utc, end_utc)
        rows = con.execute(sql, params).fetchall()
        return tuple(HistoryPoint(int(r[0]), None if r[1] is None else float(r[1]), int(r[2])) for r in rows)

    def _query_covariates(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef,
        names: tuple[str, ...], start_utc: int, end_utc: int,
    ) -> tuple[tuple[str, tuple[CovariatePoint, ...]], ...]:
        if start_utc >= end_utc:
            return tuple((name, ()) for name in names)
        result: list[tuple[str, tuple[CovariatePoint, ...]]] = []
        for name in names:
            cov_spec = spec.covariate_map[name]
            agg = "AVG" if (cov_spec.rollup == RollupAgg.AVG or ref.level == "per_active_mean") else "SUM"
            sql, params = _target_cov_sql(spec, ref, name, agg, start_utc, end_utc)
            rows = con.execute(sql, params).fetchall()
            result.append((name, tuple(CovariatePoint(int(r[0]), float(r[1])) for r in rows if r[1] is not None)))
        return tuple(result)

    def _query_children(
        self, con: duckdb.DuckDBPyConnection, spec: SourceSpec, ref: SeriesRef,
        as_of_utc: int, history_spec: HistorySpec,
    ) -> tuple[SeriesHistory, ...]:
        child_lb = history_spec.effective_children_lookback_seconds
        if not history_spec.include_children or ref.level == "entity" or child_lb == 0:
            return ()
        c_start, c_end = history_window_bounds(as_of_utc, child_lb)
        obs_by_ent: dict[str, list[HistoryPoint]] = defaultdict(list)
        sql, params = _child_obs_sql(spec, ref, c_start, c_end)
        for r in con.execute(sql, params).fetchall():
            obs_by_ent[str(r[0])].append(HistoryPoint(int(r[1]), None if r[2] is None else float(r[2]), int(r[3])))
        cov_by_ent: dict[str, dict[str, list[CovariatePoint]]] = {}
        for cov_name in history_spec.covariates:
            c_sql, c_params = _child_cov_sql(spec, ref, cov_name, c_start, c_end)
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
        with self._store.open_query_connection() as con:
            points = self._query_points(con, spec, resolved, start_utc, end_utc)
            covs = self._query_covariates(con, spec, resolved, history_spec.covariates, start_utc, end_utc)
            children = self._query_children(con, spec, resolved, as_of_utc, history_spec)
            cohort_size = _query_cohort_size(con, resolved)
        target = SeriesHistory(resolved, start_utc, as_of_utc, points, covariates=covs)
        return ForecastContext(resolved, as_of_utc, spec.timezone, target, children=children, cohort_size=cohort_size)

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        resolved = self.resolve_series(series)
        validate_5m_timestamp(target_utc)
        spec = self._get_spec(resolved.source)
        with self._store.open_query_connection() as con:
            pts = self._query_points(con, spec, resolved, target_utc, target_utc + INTERVAL_SECONDS)
        return pts[0] if pts else None
