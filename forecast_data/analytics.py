"""Analytical query engine over unified DuckDB/Parquet + SQLite views.

User docs:
    Construct `AnalyticsService(store, clock)` to query data freshness
    (`get_health`), entity/hierarchy catalogs (`list_entities`), native or
    downsampled time series with optional covariates (`get_series`), native
    5-minute summary statistics (`get_stats` for `24h`, `7d`, `30d`, `90d`,
    `1y`, and `selected`), and diurnal/duration/histogram profiles
    (`get_profile`).

Maintainer docs:
    Depends only on `DuckDbParquetStore`, `Clock`, `models`, `duckdb`, and
    Python stdlib (strict one-way DAG; never imports `state.py` or `web`).
    Stats and profile queries always operate on native 5-minute observations,
    excluding `is_missing` rows from quantiles while counting them toward
    completeness.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

import duckdb

from forecast_data.boundaries.clock import Clock
from forecast_data.models import INTERVAL_SECONDS, Source, to_epoch_utc, validate_5m_timestamp
from forecast_data.storage.duckdb_store import DuckDbParquetStore

RESOLUTION_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "1d": 86400}
AUTO_5M_MAX_SPAN = 14 * 86400
AUTO_1H_MAX_SPAN = 90 * 86400
STATS_WINDOWS: tuple[tuple[str, int], ...] = (
    ("24h", 86400), ("7d", 7 * 86400), ("30d", 30 * 86400), ("90d", 90 * 86400), ("1y", 365 * 86400),
)
NZ_LEVELS: tuple[str, ...] = ("nz_total", "island", "region", "network", "gxp")
HPM_MODES: tuple[str, ...] = ("fleet_total", "per_active_mean", "fixed_cohort", "entity")
NZ_COVARIATES: tuple[str, ...] = ("generation_kw", "price_nzd_per_mwh")
HPM_COVARIATES: tuple[str, ...] = ("immersion_kw", "heat_kw", "outside_temp_c", "room_temp_c")
COHORT_PRESETS: tuple[tuple[str, int], ...] = (
    ("2024-01-01", 1704067200), ("2025-01-01", 1735689600), ("2026-01-01", 1767225600),
)


def choose_resolution(start_utc: int, end_utc: int, requested: str = "auto") -> str:
    """Resolve `auto|5m|1h|1d` display resolution from `[start_utc, end_utc)`."""
    if requested != "auto":
        if requested not in RESOLUTION_SECONDS:
            raise ValueError(f"Unsupported resolution: {requested!r}")
        return requested
    span = end_utc - start_utc
    return "5m" if span <= AUTO_5M_MAX_SPAN else ("1h" if span <= AUTO_1H_MAX_SPAN else "1d")


@dataclass(frozen=True)
class SeriesQuery:
    """Validated query parameters for time-series, stats, and profile requests."""
    source: Source
    start_utc: int
    end_utc: int
    level: str = "nz_total"
    mode: str = "fleet_total"
    keys: tuple[str, ...] = ()
    resolution: str = "auto"
    covariate: str | None = None
    cohort_before_utc: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, Source):
            raise ValueError(f"source must be Source, got {self.source!r}")
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.end_utc)
        if self.start_utc >= self.end_utc:
            raise ValueError(f"start_utc ({self.start_utc}) must be < end_utc ({self.end_utc})")
        if self.resolution != "auto" and self.resolution not in RESOLUTION_SECONDS:
            raise ValueError(f"Unsupported resolution: {self.resolution!r}")
        object.__setattr__(self, "keys", tuple(k.strip() for k in self.keys if k and k.strip()))
        self._validate_source_fields()

    def _validate_source_fields(self) -> None:
        if self.source == Source.NZ_EMI:
            if self.level not in NZ_LEVELS:
                raise ValueError(f"Unsupported NZ level: {self.level!r}")
            if self.covariate is not None and self.covariate not in NZ_COVARIATES:
                raise ValueError(f"Unsupported NZ covariate: {self.covariate!r}")
            return
        if self.mode not in HPM_MODES:
            raise ValueError(f"Unsupported heatpump mode: {self.mode!r}")
        if self.covariate is not None and self.covariate not in HPM_COVARIATES:
            raise ValueError(f"Unsupported heatpump covariate: {self.covariate!r}")
        if self.mode == "fixed_cohort" and self.cohort_before_utc is None:
            raise ValueError("cohort_before_utc is required for fixed_cohort mode")
        if self.mode == "entity" and not self.keys:
            raise ValueError("At least one entity key is required for heatpump entity mode")

    @property
    def resolved_resolution(self) -> str:
        return choose_resolution(self.start_utc, self.end_utc, self.resolution)

    @property
    def bucket_seconds(self) -> int:
        return RESOLUTION_SECONDS[self.resolved_resolution]

    @property
    def single_series_key(self) -> str:
        if self.source == Source.NZ_EMI:
            if self.level == "nz_total":
                return "NZ"
            if not self.keys:
                raise ValueError(f"A key is required for NZ level {self.level!r} stats/profile")
            return self.keys[0]
        return self.keys[0] if self.mode == "entity" else self.mode


@dataclass(frozen=True)
class SourceFreshness:
    source: str
    earliest_utc: int | None
    latest_utc: int | None
    lag_seconds: int | None
    observation_count: int
    entity_count: int


@dataclass(frozen=True)
class HealthSummary:
    status: str
    now_utc: int
    sources: dict[str, SourceFreshness]


@dataclass(frozen=True)
class EntityItem:
    entity_id: str
    name: str
    first_seen_utc: int | None
    last_seen_utc: int | None
    metadata: dict[str, str]


@dataclass(frozen=True)
class EntityCatalog:
    source: str
    levels: tuple[str, ...]
    modes: tuple[str, ...]
    covariates: tuple[str, ...]
    islands: tuple[str, ...]
    regions: tuple[str, ...]
    networks: tuple[str, ...]
    cohort_presets: tuple[tuple[str, int], ...]
    entities: tuple[EntityItem, ...]


@dataclass(frozen=True)
class SeriesPoint:
    timestamp_utc: int
    load_kw: float | None
    min_kw: float | None
    max_kw: float | None
    active_entities: float
    covariate: float | None = None


@dataclass(frozen=True)
class NamedSeries:
    key: str
    points: tuple[SeriesPoint, ...]
    cohort_size: int | None = None


@dataclass(frozen=True)
class SeriesResponse:
    source: str
    start_utc: int
    end_utc: int
    resolution: str
    covariate: str | None
    series: tuple[NamedSeries, ...]


_NZ_LEVEL_EXPR: dict[str, str] = {
    "nz_total": "'NZ'", "island": "h.island", "region": "h.region", "network": "h.network",
}
_NZ_HIER_JOIN = (
    "JOIN v_nz_hierarchy h ON o.entity_id = h.poc "
    "AND CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE 'Pacific/Auckland') AS DATE) >= CAST(h.start_date AS DATE) "
    "AND (h.end_date IS NULL OR CAST((to_timestamp(o.timestamp_utc) AT TIME ZONE 'Pacific/Auckland') AS DATE) <= CAST(h.end_date AS DATE))"
)


def _in_placeholders(keys: tuple[str, ...]) -> str:
    return ", ".join("?" for _ in keys)


def _nz_base_cte(level: str, keys: tuple[str, ...], start_utc: int, end_utc: int) -> tuple[str, list[object]]:
    params: list[object] = [start_utc, end_utc]
    if level == "gxp":
        key_sql = f"AND entity_id IN ({_in_placeholders(keys)}) " if keys else ""
        params.extend(keys)
        sql = (
            "SELECT timestamp_utc, entity_id AS group_key, "
            "SUM(load_kw) FILTER (WHERE NOT is_missing) AS load_kw, "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_entities "
            f"FROM v_observations WHERE source = 'nz_emi' AND timestamp_utc >= ? AND timestamp_utc < ? {key_sql}"
            "GROUP BY timestamp_utc, entity_id"
        )
        return sql, params
    grp = _NZ_LEVEL_EXPR[level]
    key_sql = f"WHERE group_key IN ({_in_placeholders(keys)}) " if (keys and level != "nz_total") else ""
    if keys and level != "nz_total":
        params.extend(keys)
    sql = (
        f"SELECT timestamp_utc, group_key, SUM(load_kw) FILTER (WHERE NOT is_missing) AS load_kw, "
        "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_entities FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.load_kw, o.is_missing, {grp} AS group_key "
        f"FROM v_observations o {_NZ_HIER_JOIN} "
        "WHERE o.source = 'nz_emi' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.network ASC) = 1"
        f") {key_sql}GROUP BY timestamp_utc, group_key"
    )
    return sql, params


def _hpm_base_cte(
    mode: str, keys: tuple[str, ...], cohort_before_utc: int | None, start_utc: int, end_utc: int
) -> tuple[str, list[object]]:
    params: list[object] = [start_utc, end_utc]
    if mode == "entity":
        params.extend(keys)
        sql = (
            "SELECT timestamp_utc, entity_id AS group_key, "
            "SUM(load_kw) FILTER (WHERE NOT is_missing) AS load_kw, "
            "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_entities "
            f"FROM v_observations WHERE source = 'heatpump' AND timestamp_utc >= ? AND timestamp_utc < ? "
            f"AND entity_id IN ({_in_placeholders(keys)}) GROUP BY timestamp_utc, entity_id"
        )
        return sql, params
    if mode == "fixed_cohort":
        assert cohort_before_utc is not None
        params.append(cohort_before_utc)
        sql = (
            "SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, "
            "SUM(o.load_kw) FILTER (WHERE NOT o.is_missing) AS load_kw, "
            "COUNT(DISTINCT o.entity_id) FILTER (WHERE NOT o.is_missing) AS active_entities "
            "FROM v_observations o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = 'heatpump' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        )
        return sql, params
    agg = "AVG(load_kw)" if mode == "per_active_mean" else "SUM(load_kw)"
    sql = (
        f"SELECT timestamp_utc, '{mode}' AS group_key, {agg} FILTER (WHERE NOT is_missing) AS load_kw, "
        "COUNT(DISTINCT entity_id) FILTER (WHERE NOT is_missing) AS active_entities "
        "FROM v_observations WHERE source = 'heatpump' AND timestamp_utc >= ? AND timestamp_utc < ? "
        "GROUP BY timestamp_utc"
    )
    return sql, params


def _base_5m_cte(
    query: SeriesQuery, start_utc: int, end_utc: int, *, keys_override: tuple[str, ...] | None = None
) -> tuple[str, list[object]]:
    keys = query.keys if keys_override is None else keys_override
    if query.source == Source.NZ_EMI:
        return _nz_base_cte(query.level, keys, start_utc, end_utc)
    return _hpm_base_cte(query.mode, keys, query.cohort_before_utc, start_utc, end_utc)


def _nz_covariate_cte(query: SeriesQuery, col: str) -> tuple[str, list[object]]:
    params: list[object] = [query.start_utc, query.end_utc]
    agg = "SUM" if col == "generation_kw" else "AVG"
    if query.level == "gxp":
        key_sql = f"AND entity_id IN ({_in_placeholders(query.keys)}) " if query.keys else ""
        params.extend(query.keys)
        return (
            f"SELECT timestamp_utc, entity_id AS group_key, {agg}({col}) AS cov_val "
            f"FROM v_covariates WHERE source = 'nz_emi' AND timestamp_utc >= ? AND timestamp_utc < ? {key_sql}"
            "GROUP BY timestamp_utc, entity_id"
        ), params
    grp = _NZ_LEVEL_EXPR[query.level]
    key_sql = f"WHERE group_key IN ({_in_placeholders(query.keys)}) " if (query.keys and query.level != "nz_total") else ""
    if query.keys and query.level != "nz_total":
        params.extend(query.keys)
    return (
        f"SELECT timestamp_utc, group_key, {agg}({col}) AS cov_val FROM ("
        f"SELECT o.timestamp_utc, o.entity_id, o.{col}, {grp} AS group_key "
        f"FROM v_covariates o {_NZ_HIER_JOIN} "
        "WHERE o.source = 'nz_emi' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? AND h.include_in_parent_rollup = 1 "
        "QUALIFY row_number() OVER (PARTITION BY o.timestamp_utc, o.entity_id ORDER BY h.start_date DESC, h.network ASC) = 1"
        f") {key_sql}GROUP BY timestamp_utc, group_key"
    ), params


def _hpm_covariate_cte(query: SeriesQuery, col: str) -> tuple[str, list[object]]:
    params: list[object] = [query.start_utc, query.end_utc]
    agg = "SUM" if (col in ("immersion_kw", "heat_kw") and query.mode in ("fleet_total", "fixed_cohort")) else "AVG"
    if query.mode == "entity":
        params.extend(query.keys)
        return (
            f"SELECT timestamp_utc, entity_id AS group_key, {agg}({col}) AS cov_val FROM v_covariates "
            f"WHERE source = 'heatpump' AND timestamp_utc >= ? AND timestamp_utc < ? "
            f"AND entity_id IN ({_in_placeholders(query.keys)}) GROUP BY timestamp_utc, entity_id"
        ), params
    if query.mode == "fixed_cohort":
        assert query.cohort_before_utc is not None
        params.append(query.cohort_before_utc)
        return (
            f"SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, {agg}(o.{col}) AS cov_val "
            "FROM v_covariates o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = 'heatpump' AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        ), params
    return (
        f"SELECT timestamp_utc, '{query.mode}' AS group_key, {agg}({col}) AS cov_val FROM v_covariates "
        "WHERE source = 'heatpump' AND timestamp_utc >= ? AND timestamp_utc < ? GROUP BY timestamp_utc"
    ), params


def _covariate_cte(query: SeriesQuery) -> tuple[str, list[object]]:
    assert query.covariate is not None
    if query.source == Source.NZ_EMI:
        return _nz_covariate_cte(query, query.covariate)
    return _hpm_covariate_cte(query, query.covariate)


def _query_cohort_size(con: duckdb.DuckDBPyConnection, query: SeriesQuery) -> int | None:
    if query.source != Source.HEATPUMP or query.mode != "fixed_cohort":
        return None
    row = con.execute(
        "SELECT COUNT(*) FROM v_entities WHERE source = 'heatpump' "
        "AND first_seen_utc IS NOT NULL AND first_seen_utc < ?",
        [query.cohort_before_utc],
    ).fetchone()
    return 0 if row is None else int(row[0])

