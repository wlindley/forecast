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


@dataclass(frozen=True)
class StatsRow:
    window: str
    start_utc: int
    end_utc: int
    expected_slots: int
    valid_slots: int
    min_kw: float | None
    p05_kw: float | None
    p50_kw: float | None
    mean_kw: float | None
    std_kw: float | None
    p95_kw: float | None
    p99_kw: float | None
    p999_kw: float | None
    max_kw: float | None
    active_entities: float

    @property
    def completeness_pct(self) -> float:
        return 0.0 if self.expected_slots <= 0 else min(100.0, 100.0 * self.valid_slots / self.expected_slots)

    @property
    def peak_to_p50(self) -> float | None:
        return None if (self.max_kw is None or self.p50_kw is None or self.p50_kw <= 0) else self.max_kw / self.p50_kw


@dataclass(frozen=True)
class StatsResponse:
    source: str
    series_key: str
    anchor_utc: int
    rows: tuple[StatsRow, ...]


@dataclass(frozen=True)
class DiurnalBin:
    hour: int
    count: int
    p05_kw: float | None
    p50_kw: float | None
    p95_kw: float | None
    mean_kw: float | None


@dataclass(frozen=True)
class DurationPoint:
    exceedance_pct: float
    load_kw: float


@dataclass(frozen=True)
class HistogramBin:
    bin_start_kw: float
    bin_end_kw: float
    count: int


@dataclass(frozen=True)
class ProfileResponse:
    source: str
    series_key: str
    start_utc: int
    end_utc: int
    timezone: str
    weekday: tuple[DiurnalBin, ...]
    weekend: tuple[DiurnalBin, ...]
    duration_curve: tuple[DurationPoint, ...]
    histogram: tuple[HistogramBin, ...]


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

class AnalyticsService:
    """Read-only analytical query service backed by unified DuckDB views."""

    def __init__(self, store: DuckDbParquetStore, clock: Clock) -> None:
        self._store = store
        self._clock = clock

    def get_health(self) -> HealthSummary:
        """Return per-source data freshness, row counts, and entity counts."""
        now_utc = to_epoch_utc(self._clock.now_utc())
        with self._store.open_query_connection() as con:
            obs_map = {
                str(r[0]): (r[1], r[2], int(r[3]))
                for r in con.execute(
                    "SELECT source, MIN(timestamp_utc), MAX(timestamp_utc), COUNT(*) "
                    "FROM v_observations WHERE NOT is_missing GROUP BY source"
                ).fetchall()
            }
            ent_map = {
                str(r[0]): int(r[1])
                for r in con.execute("SELECT source, COUNT(*) FROM v_entities GROUP BY source").fetchall()
            }
        sources: dict[str, SourceFreshness] = {}
        for src in (Source.NZ_EMI.value, Source.HEATPUMP.value):
            earliest, latest, count = obs_map.get(src, (None, None, 0))
            lag = None if latest is None else max(0, now_utc - int(latest))
            sources[src] = SourceFreshness(
                src, None if earliest is None else int(earliest), None if latest is None else int(latest),
                lag, count, ent_map.get(src, 0),
            )
        return HealthSummary(status="ok", now_utc=now_utc, sources=sources)

    def list_entities(self, source: Source) -> EntityCatalog:
        """Return hierarchy/mode options, available covariates, and catalog entities."""
        with self._store.open_query_connection() as con:
            ent_rows = con.execute(
                "SELECT entity_id, name, metadata_json, first_seen_utc, last_seen_utc "
                "FROM v_entities WHERE source = ? ORDER BY entity_id",
                [source.value],
            ).fetchall()
            islands, regions, networks = (), (), ()
            if source == Source.NZ_EMI:
                islands = tuple(str(r[0]) for r in con.execute("SELECT DISTINCT island FROM v_nz_hierarchy ORDER BY 1").fetchall())
                regions = tuple(str(r[0]) for r in con.execute("SELECT DISTINCT region FROM v_nz_hierarchy ORDER BY 1").fetchall())
                networks = tuple(str(r[0]) for r in con.execute("SELECT DISTINCT network FROM v_nz_hierarchy ORDER BY 1").fetchall())
        entities = tuple(
            EntityItem(
                str(r[0]), str(r[1]), None if r[3] is None else int(r[3]), None if r[4] is None else int(r[4]),
                json.loads(str(r[2])) if r[2] else {},
            )
            for r in ent_rows
        )
        if source == Source.NZ_EMI:
            return EntityCatalog(source.value, NZ_LEVELS, (), NZ_COVARIATES, islands, regions, networks, (), entities)
        return EntityCatalog(source.value, (), HPM_MODES, HPM_COVARIATES, (), (), (), COHORT_PRESETS, entities)

    def get_series(self, query: SeriesQuery) -> SeriesResponse:
        """Query native or downsampled load time series (with optional covariate)."""
        base_sql, params = _base_5m_cte(query, query.start_utc, query.end_utc)
        bucket_s = query.bucket_seconds
        if query.covariate is not None:
            cov_sql, cov_params = _covariate_cte(query)
            params.extend(cov_params)
            cte = f"WITH base AS ({base_sql}), cov AS ({cov_sql}) "
            join_sql, cov_col = "LEFT JOIN cov c ON b.timestamp_utc = c.timestamp_utc AND b.group_key = c.group_key ", "AVG(c.cov_val)"
        else:
            cte, join_sql, cov_col = f"WITH base AS ({base_sql}) ", "", "CAST(NULL AS DOUBLE)"
        sql = (
            f"{cte}SELECT b.group_key, (b.timestamp_utc // {bucket_s}) * {bucket_s} AS ts, "
            f"AVG(b.load_kw), MIN(b.load_kw), MAX(b.load_kw), AVG(b.active_entities), {cov_col} "
            f"FROM base b {join_sql}GROUP BY b.group_key, ts ORDER BY b.group_key, ts"
        )
        with self._store.open_query_connection() as con:
            cohort_size = _query_cohort_size(con, query)
            rows = con.execute(sql, params).fetchall()
        grouped: dict[str, list[SeriesPoint]] = defaultdict(list)
        for r in rows:
            grouped[str(r[0])].append(SeriesPoint(int(r[1]), r[2], r[3], r[4], float(r[5] or 0.0), r[6]))
        series = tuple(NamedSeries(k, tuple(pts), cohort_size) for k, pts in grouped.items())
        return SeriesResponse(query.source.value, query.start_utc, query.end_utc, query.resolved_resolution, query.covariate, series)

    def get_stats(self, query: SeriesQuery, *, anchor_utc: int | None = None) -> StatsResponse:
        """Compute exact native 5-minute summary stats across trailing and selected windows."""
        series_key = query.single_series_key
        anchor = query.end_utc if anchor_utc is None else validate_5m_timestamp(anchor_utc)
        windows = [(lbl, max(0, anchor - span), anchor) for lbl, span in STATS_WINDOWS] + [
            ("selected", query.start_utc, query.end_utc)
        ]
        keys_ov = _single_key_override(query, series_key)
        base_sql, params = _base_5m_cte(
            query, min(w[1] for w in windows), max(w[2] for w in windows), keys_override=keys_ov,
        )
        unions: list[str] = []
        for idx, (lbl, w_start, w_end) in enumerate(windows):
            unions.append(
                f"SELECT {idx} AS ord, ? AS win, ? AS ws, ? AS we, COUNT(load_kw), MIN(load_kw), "
                "quantile_cont(load_kw, 0.05), quantile_cont(load_kw, 0.50), AVG(load_kw), "
                "stddev_pop(load_kw), quantile_cont(load_kw, 0.95), quantile_cont(load_kw, 0.99), "
                "quantile_cont(load_kw, 0.999), MAX(load_kw), "
                "COALESCE(AVG(active_entities) FILTER (WHERE load_kw IS NOT NULL), 0.0) "
                "FROM base WHERE timestamp_utc >= ? AND timestamp_utc < ?"
            )
            params.extend([lbl, w_start, w_end, w_start, w_end])
        sql = f"WITH base AS ({base_sql}) SELECT * FROM ({' UNION ALL '.join(unions)}) ORDER BY ord"
        with self._store.open_query_connection() as con:
            raw = con.execute(sql, params).fetchall()
        rows = tuple(
            StatsRow(
                str(r[1]), int(r[2]), int(r[3]), max(1, (int(r[3]) - int(r[2])) // INTERVAL_SECONDS),
                int(r[4]), r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], float(r[14] or 0.0),
            )
            for r in raw
        )
        return StatsResponse(query.source.value, series_key, anchor, rows)

    def get_profile(self, query: SeriesQuery, *, bins: int = 30) -> ProfileResponse:
        """Compute native 5-minute diurnal bands, load duration curve, and histogram."""
        if bins < 1 or bins > 200:
            raise ValueError(f"bins must be in 1..200, got {bins!r}")
        series_key = query.single_series_key
        tz = "Pacific/Auckland" if query.source == Source.NZ_EMI else "UTC"
        base_sql, params = _base_5m_cte(
            query, query.start_utc, query.end_utc, keys_override=_single_key_override(query, series_key),
        )
        with self._store.open_query_connection() as con:
            con.execute(f"CREATE TEMP TABLE _prof_base AS ({base_sql})", params)
            weekday, weekend = _query_diurnal(con, tz)
            duration = _query_duration_curve(con)
            histogram = _query_histogram(con, bins)
        return ProfileResponse(
            query.source.value, series_key, query.start_utc, query.end_utc, tz,
            weekday, weekend, duration, histogram,
        )


def _single_key_override(query: SeriesQuery, series_key: str) -> tuple[str, ...]:
    if (query.source == Source.NZ_EMI and query.level != "nz_total") or (
        query.source == Source.HEATPUMP and query.mode == "entity"
    ):
        return (series_key,)
    return ()


def _query_diurnal(con: duckdb.DuckDBPyConnection, tz: str) -> tuple[tuple[DiurnalBin, ...], tuple[DiurnalBin, ...]]:
    rows = con.execute(
        "WITH v AS (SELECT load_kw, "
        f"EXTRACT(HOUR FROM (to_timestamp(timestamp_utc) AT TIME ZONE '{tz}'))::INTEGER AS hr, "
        f"CASE WHEN EXTRACT(ISODOW FROM (to_timestamp(timestamp_utc) AT TIME ZONE '{tz}')) <= 5 "
        "THEN 'weekday' ELSE 'weekend' END AS dt FROM _prof_base WHERE load_kw IS NOT NULL) "
        "SELECT dt, hr, COUNT(*), quantile_cont(load_kw, 0.05), quantile_cont(load_kw, 0.50), "
        "quantile_cont(load_kw, 0.95), AVG(load_kw) FROM v GROUP BY dt, hr"
    ).fetchall()
    buckets: dict[str, dict[int, DiurnalBin]] = {"weekday": {}, "weekend": {}}
    for r in rows:
        buckets[str(r[0])][int(r[1])] = DiurnalBin(int(r[1]), int(r[2]), r[3], r[4], r[5], r[6])
    return (
        tuple(buckets["weekday"].get(h, DiurnalBin(h, 0, None, None, None, None)) for h in range(24)),
        tuple(buckets["weekend"].get(h, DiurnalBin(h, 0, None, None, None, None)) for h in range(24)),
    )


def _query_duration_curve(con: duckdb.DuckDBPyConnection) -> tuple[DurationPoint, ...]:
    probs = [round(1.0 - p / 100.0, 2) for p in range(101)]
    row = con.execute(
        f"SELECT quantile_cont(load_kw, {probs}) FROM _prof_base WHERE load_kw IS NOT NULL"
    ).fetchone()
    if row is None or row[0] is None:
        return ()
    return tuple(DurationPoint(float(pct), float(val)) for pct, val in enumerate(row[0]))


def _query_histogram(con: duckdb.DuckDBPyConnection, bins: int) -> tuple[HistogramBin, ...]:
    bounds = con.execute(
        "SELECT MIN(load_kw), MAX(load_kw), COUNT(*) FROM _prof_base WHERE load_kw IS NOT NULL"
    ).fetchone()
    if bounds is None or int(bounds[2]) == 0:
        return ()
    lo, hi, cnt = float(bounds[0]), float(bounds[1]), int(bounds[2])
    if hi <= lo:
        return (HistogramBin(lo, hi, cnt),)
    width = (hi - lo) / bins
    raw = con.execute(
        "SELECT GREATEST(0, LEAST(FLOOR((load_kw - ?) / ?)::INTEGER, ? - 1)) AS b, COUNT(*) "
        "FROM _prof_base WHERE load_kw IS NOT NULL GROUP BY b",
        [lo, width, bins],
    ).fetchall()
    counts = {int(r[0]): int(r[1]) for r in raw}
    return tuple(HistogramBin(lo + i * width, lo + (i + 1) * width, counts.get(i, 0)) for i in range(bins))
