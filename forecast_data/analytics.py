"""Source-agnostic analytical query engine over unified DuckDB/Parquet + SQLite views.

User docs:
    Construct `AnalyticsService(store, clock, specs, max_concurrent_queries=None)`
    with the active `SourceSpec` definitions (e.g. from `default_source_specs()`)
    to list source metadata (`list_sources`), query lightweight process
    liveness (`get_liveness`) or fingerprint-cached data freshness
    (`get_health`, `get_source_bounds`), entity/hierarchy catalogs
    (`list_entities`), native or downsampled time series with optional
    covariates (`get_series`, `explain_series`), single-pass native 5-minute summary statistics
    (`get_stats`, defaulting to `24h`/`7d`/`selected` with `windows="all"` for
    extended windows), and diurnal/duration/histogram profiles (`get_profile`).

Maintainer docs:
    Depends only on `DuckDbParquetStore`, `Clock`, `models`, `duckdb`, and
    Python stdlib (strict one-way DAG; zero concrete source imports). Hierarchy
    queries pre-resolve effective-dated `entity_hierarchy` rows into disjoint
    UTC spans (`resolve_hierarchy_intervals`) loaded into temp table `_hier_map`,
    eliminating per-row `AT TIME ZONE` and `QUALIFY` window sorts. Optional
    `max_concurrent_queries` caps concurrent DuckDB executions via a semaphore.
"""
from __future__ import annotations

import contextlib
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import duckdb

from forecast_common.clock import Clock
from forecast_common.validation import require_pos_int
from forecast_data.models import (
    INTERVAL_SECONDS,
    CovariateSpec,
    RollupAgg,
    SourceSpec,
    to_epoch_utc,
    validate_5m_timestamp,
    validate_source_id,
)
from forecast_data.storage.duckdb_store import (
    DuckDbParquetStore,
    ScopedDuckDbConnection,
    SourceFreshnessStats,
)
from forecast_data.storage.query_helpers import (
    ResolvedHierarchySpan,
    hier_join_clauses,
    in_placeholders,
    query_cohort_size,
    resolve_hierarchy_intervals,
    sql_quote,
)

_QueryCon = duckdb.DuckDBPyConnection | ScopedDuckDbConnection

RESOLUTION_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "1d": 86400}
AUTO_5M_MAX_SPAN = 14 * 86400
AUTO_1H_MAX_SPAN = 90 * 86400
DEFAULT_STATS_WINDOWS: tuple[tuple[str, int], ...] = (("24h", 86400), ("7d", 7 * 86400))
EXTENDED_STATS_WINDOWS: tuple[tuple[str, int], ...] = (
    ("24h", 86400), ("7d", 7 * 86400), ("30d", 30 * 86400), ("90d", 90 * 86400), ("1y", 365 * 86400),
)
_STATS_WINDOW_MAP: dict[str, int] = dict(EXTENDED_STATS_WINDOWS)


def resolve_stats_windows(windows: str | Sequence[str] | None = None) -> tuple[tuple[str, int], ...]:
    """Resolve `default|all|comma-list|sequence` into ordered `(label, span_seconds)` pairs."""
    if windows is None or windows == "default":
        return DEFAULT_STATS_WINDOWS
    if windows == "all":
        return EXTENDED_STATS_WINDOWS
    raw = [p.strip() for p in windows.split(",") if p.strip()] if isinstance(windows, str) else [str(p).strip() for p in windows if str(p).strip()]
    if not raw:
        raise ValueError("windows must specify at least one window name")
    out: list[tuple[str, int]] = []
    for name in dict.fromkeys(raw):
        if name not in _STATS_WINDOW_MAP:
            raise ValueError(f"Unsupported stats window: {name!r}")
        out.append((name, _STATS_WINDOW_MAP[name]))
    return tuple(out)


FLEET_MODES: tuple[str, ...] = ("fleet_total", "per_active_mean", "fixed_cohort")
FLEET_MODE_LABELS: dict[str, str] = {
    "fleet_total": "Fleet Total",
    "per_active_mean": "Per-Active-Site Mean",
    "fixed_cohort": "Fixed Cohort",
}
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
class LevelOption:
    name: str
    label: str
    requires_keys: bool
    requires_cohort: bool = False


@dataclass(frozen=True)
class CovariateOption:
    name: str
    label: str
    rollup: str


@dataclass(frozen=True)
class SourceMetadata:
    source_id: str
    display_name: str
    timezone: str
    earliest_date: str
    entity_level_label: str
    default_level: str
    supports_fleet_modes: bool
    supports_live: bool
    supports_reconcile: bool
    attribution: str
    levels: tuple[LevelOption, ...]
    covariates: tuple[CovariateOption, ...]


@dataclass(frozen=True)
class SeriesQuery:
    """Validated query parameters for time-series, stats, and profile requests."""
    source: str
    start_utc: int
    end_utc: int
    level: str | None = None
    keys: tuple[str, ...] = ()
    resolution: str = "auto"
    covariate: str | None = None
    cohort_before_utc: int | None = None

    def __post_init__(self) -> None:
        validate_source_id(self.source)
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.end_utc)
        if self.start_utc >= self.end_utc:
            raise ValueError(f"start_utc ({self.start_utc}) must be < end_utc ({self.end_utc})")
        if self.resolution != "auto" and self.resolution not in RESOLUTION_SECONDS:
            raise ValueError(f"Unsupported resolution: {self.resolution!r}")
        object.__setattr__(self, "keys", tuple(k.strip() for k in self.keys if k and k.strip()))

    @property
    def resolved_resolution(self) -> str:
        return choose_resolution(self.start_utc, self.end_utc, self.resolution)

    @property
    def bucket_seconds(self) -> int:
        return RESOLUTION_SECONDS[self.resolved_resolution]


@dataclass(frozen=True)
class _ResolvedQuery:
    spec: SourceSpec
    query: SeriesQuery
    level: str
    covariate_spec: CovariateSpec | None

    @property
    def is_hierarchy(self) -> bool:
        return self.level in self.spec.hierarchy_level_map

    def hier_filter_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        return keys if (keys and self.spec.hierarchy_level_map[self.level].default_key is None) else ()

    def single_series_key(self) -> str:
        if self.level in self.spec.hierarchy_level_map:
            default_key = self.spec.hierarchy_level_map[self.level].default_key
            if default_key is not None:
                return default_key
        if self.level in FLEET_MODES:
            return self.level
        if not self.query.keys:
            raise ValueError(f"A key is required for level {self.level!r} stats/profile")
        return self.query.keys[0]

    def single_key_override(self, series_key: str) -> tuple[str, ...]:
        if self.level in FLEET_MODES:
            return ()
        if self.level in self.spec.hierarchy_level_map and self.spec.hierarchy_level_map[self.level].default_key is not None:
            return ()
        return (series_key,)


@dataclass(frozen=True)
class SourceFreshness:
    source: str
    earliest_utc: int | None
    latest_utc: int | None
    lag_seconds: int | None
    observation_count: int
    entity_count: int


@dataclass(frozen=True)
class LivenessSummary:
    status: str
    now_utc: int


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
    display_name: str
    timezone: str
    default_level: str
    levels: tuple[LevelOption, ...]
    covariates: tuple[CovariateOption, ...]
    groups: dict[str, tuple[str, ...]]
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
    covariate_label: str | None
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
class DailyCompletenessRow:
    """One UTC calendar day's 5-minute slot completeness for a source's default series."""
    day_utc: int
    expected_slots: int
    valid_slots: int
    active_entities: float

    @property
    def completeness_pct(self) -> float:
        return 0.0 if self.expected_slots <= 0 else min(100.0, 100.0 * self.valid_slots / self.expected_slots)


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


def _spec_levels(spec: SourceSpec) -> tuple[LevelOption, ...]:
    opts = [LevelOption(h.name, h.label, requires_keys=h.default_key is None) for h in spec.hierarchy_levels]
    if spec.supports_fleet_modes:
        opts.extend(
            LevelOption(m, FLEET_MODE_LABELS[m], requires_keys=False, requires_cohort=(m == "fixed_cohort"))
            for m in FLEET_MODES
        )
    opts.append(LevelOption("entity", spec.entity_level_label, requires_keys=True))
    return tuple(opts)


def _spec_covariates(spec: SourceSpec) -> tuple[CovariateOption, ...]:
    return tuple(CovariateOption(c.name, c.label, c.rollup.value) for c in spec.plot_covariates)


def _spec_to_metadata(spec: SourceSpec) -> SourceMetadata:
    return SourceMetadata(
        source_id=spec.source_id, display_name=spec.display_name, timezone=spec.timezone,
        earliest_date=spec.earliest_date.isoformat(), entity_level_label=spec.entity_level_label,
        default_level=spec.default_level, supports_fleet_modes=spec.supports_fleet_modes,
        supports_live=spec.supports_live, supports_reconcile=spec.supports_reconcile,
        attribution=spec.attribution, levels=_spec_levels(spec), covariates=_spec_covariates(spec),
    )


def _maybe_prepare_hier_map(
    con: _QueryCon, store: DuckDbParquetStore, resolved: _ResolvedQuery,
    keys: tuple[str, ...], start_utc: int, end_utc: int,
) -> tuple[ResolvedHierarchySpan, ...]:
    if not resolved.is_hierarchy:
        return ()
    filter_keys = resolved.hier_filter_keys(keys)
    return store.prepare_hierarchy_map(
        con, resolved.spec.source_id, resolved.level,
        tz=resolved.spec.timezone, start_utc=start_utc, end_utc=end_utc, keys=filter_keys,
    )


def _hier_level_cte(
    table: str, select_aggs: str, empty_sql: str, where: str, base: list[object],
    spans: Sequence[ResolvedHierarchySpan], start_utc: int, end_utc: int, *, keyed: bool,
) -> tuple[str, list[object]]:
    if not spans:
        return empty_sql, []
    join_sql, ent_where, ent_params = hier_join_clauses(spans, start_utc, end_utc, keyed=keyed)
    return (
        f"SELECT o.timestamp_utc, h.group_key, {select_aggs} FROM {table} o {join_sql} "
        f"{where}{ent_where}GROUP BY o.timestamp_utc, h.group_key"
    ), [*base, *ent_params]


def _level_cte_sql(
    table: str, select_aggs: str, empty_sql: str, resolved: _ResolvedQuery,
    start_utc: int, end_utc: int, *, keys: tuple[str, ...],
    hier_spans: Sequence[ResolvedHierarchySpan], cov_name: str | None = None,
) -> tuple[str, list[object]]:
    level = resolved.level
    name_clause = "AND o.name = ? " if cov_name is not None else ""
    base: list[object] = (
        [resolved.spec.source_id, cov_name, start_utc, end_utc]
        if cov_name is not None else [resolved.spec.source_id, start_utc, end_utc]
    )
    where = f"WHERE o.source = ? {name_clause}AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
    if level == "entity":
        return (
            f"SELECT o.timestamp_utc, o.entity_id AS group_key, {select_aggs} FROM {table} o "
            f"{where}AND o.entity_id IN ({in_placeholders(keys)}) GROUP BY o.timestamp_utc, o.entity_id"
        ), [*base, *keys]
    if level == "fixed_cohort":
        assert resolved.query.cohort_before_utc is not None
        return (
            f"SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, {select_aggs} "
            f"FROM {table} o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            f"{where}AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        ), [*base, resolved.query.cohort_before_utc]
    if level in ("fleet_total", "per_active_mean"):
        return f"SELECT o.timestamp_utc, '{level}' AS group_key, {select_aggs} FROM {table} o {where}GROUP BY o.timestamp_utc", base
    return _hier_level_cte(
        table, select_aggs, empty_sql, where, base, hier_spans, start_utc, end_utc,
        keyed=bool(resolved.hier_filter_keys(keys)),
    )


def _base_5m_cte(
    resolved: _ResolvedQuery, start_utc: int, end_utc: int, *,
    keys_override: tuple[str, ...] | None = None, hier_spans: Sequence[ResolvedHierarchySpan] = (),
) -> tuple[str, list[object]]:
    keys = resolved.query.keys if keys_override is None else keys_override
    agg = "AVG(o.load_kw)" if resolved.level == "per_active_mean" else "SUM(o.load_kw)"
    # `(source, entity_id, timestamp_utc)` is unique and `_hier_map` spans are disjoint, so COUNT(*) is exact.
    select_aggs = f"{agg} FILTER (WHERE NOT o.is_missing) AS load_kw, COUNT(*) FILTER (WHERE NOT o.is_missing) AS active_entities"
    empty = (
        "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS group_key, "
        "CAST(NULL AS DOUBLE) AS load_kw, CAST(0 AS BIGINT) AS active_entities WHERE FALSE"
    )
    return _level_cte_sql(
        "v_observations", select_aggs, empty, resolved, start_utc, end_utc, keys=keys, hier_spans=hier_spans
    )


def _covariate_cte(
    resolved: _ResolvedQuery, *, hier_spans: Sequence[ResolvedHierarchySpan] = ()
) -> tuple[str, list[object]]:
    assert resolved.covariate_spec is not None
    q, cov = resolved.query, resolved.covariate_spec
    # Per-active-site mean averages additive kW covariates so they remain on a per-site scale.
    agg = "AVG" if (cov.rollup == RollupAgg.AVG or resolved.level == "per_active_mean") else "SUM"
    empty = (
        "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS group_key, "
        "CAST(NULL AS DOUBLE) AS cov_val WHERE FALSE"
    )
    return _level_cte_sql(
        "v_covariates", f"{agg}(o.value) AS cov_val", empty, resolved,
        q.start_utc, q.end_utc, keys=q.keys, hier_spans=hier_spans, cov_name=cov.name,
    )


def _build_series_sql(
    resolved: _ResolvedQuery, bucket_s: int, spans: Sequence[ResolvedHierarchySpan]
) -> tuple[str, list[object]]:
    q = resolved.query
    base_sql, params = _base_5m_cte(resolved, q.start_utc, q.end_utc, hier_spans=spans)
    if resolved.covariate_spec is not None:
        cov_sql, cov_params = _covariate_cte(resolved, hier_spans=spans)
        params.extend(cov_params)
        cte = f"WITH base AS ({base_sql}), cov AS ({cov_sql}) "
        join_sql = "LEFT JOIN cov c ON b.timestamp_utc = c.timestamp_utc AND b.group_key = c.group_key "
        cov_col = "AVG(c.cov_val)"
    else:
        cte, join_sql, cov_col = f"WITH base AS ({base_sql}) ", "", "CAST(NULL AS DOUBLE)"
    sql = (
        f"{cte}SELECT b.group_key, (b.timestamp_utc // {bucket_s}) * {bucket_s} AS ts, "
        f"AVG(b.load_kw), MIN(b.load_kw), MAX(b.load_kw), AVG(b.active_entities), {cov_col} "
        f"FROM base b {join_sql}GROUP BY b.group_key, ts ORDER BY b.group_key, ts"
    )
    return sql, params


def _group_series_rows(rows: Sequence[tuple[Any, ...]], cohort_size: int | None) -> tuple[NamedSeries, ...]:
    grouped: dict[str, list[SeriesPoint]] = defaultdict(list)
    for r in rows:
        grouped[str(r[0])].append(SeriesPoint(int(r[1]), r[2], r[3], r[4], float(r[5] or 0.0), r[6]))
    return tuple(NamedSeries(k, tuple(pts), cohort_size) for k, pts in grouped.items())


def _build_stats_rows(raw: Sequence[tuple[Any, ...]]) -> tuple[StatsRow, ...]:
    return tuple(
        StatsRow(
            str(r[1]), int(r[2]), int(r[3]), max(1, (int(r[3]) - int(r[2])) // INTERVAL_SECONDS),
            int(r[4]), r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], float(r[14] or 0.0),
        )
        for r in raw
    )


def _build_daily_completeness_rows(
    raw: Sequence[tuple[Any, ...]], start_utc: int, end_utc: int
) -> tuple[DailyCompletenessRow, ...]:
    by_day = {int(r[0]): (int(r[1]), float(r[2] or 0.0)) for r in raw}
    out: list[DailyCompletenessRow] = []
    day = (start_utc // 86400) * 86400
    while day < end_utc:
        win_start, win_end = max(day, start_utc), min(day + 86400, end_utc)
        expected = max(1, (win_end - win_start) // INTERVAL_SECONDS)
        valid, active = by_day.get(day, (0, 0.0))
        out.append(DailyCompletenessRow(day, expected, valid, active))
        day += 86400
    return tuple(out)


def _query_cohort_size(con: _QueryCon, resolved: _ResolvedQuery) -> int | None:
    if resolved.level != "fixed_cohort":
        return None
    assert resolved.query.cohort_before_utc is not None
    return query_cohort_size(con, resolved.spec.source_id, resolved.query.cohort_before_utc)


class AnalyticsService:
    """Read-only analytical query service driven by registered `SourceSpec` metadata."""

    def __init__(
        self,
        store: DuckDbParquetStore,
        clock: Clock,
        specs: Sequence[SourceSpec],
        *,
        max_concurrent_queries: int | None = None,
    ) -> None:
        if not specs:
            raise ValueError("At least one SourceSpec is required")
        if max_concurrent_queries is not None:
            require_pos_int(max_concurrent_queries, "max_concurrent_queries")
        self._store = store
        self._clock = clock
        self._max_concurrent_queries = max_concurrent_queries
        self._query_sem = threading.Semaphore(max_concurrent_queries) if max_concurrent_queries is not None else None
        self._freshness_lock = threading.Lock()
        self._freshness_cache: tuple[tuple[tuple[str, int, int], ...], dict[str, SourceFreshnessStats]] | None = None
        self._specs: dict[str, SourceSpec] = {}
        for spec in specs:
            if spec.source_id in self._specs:
                raise ValueError(f"Duplicate SourceSpec: {spec.source_id!r}")
            self._specs[spec.source_id] = spec

    @property
    def store(self) -> DuckDbParquetStore:
        return self._store

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def source_specs(self) -> tuple[SourceSpec, ...]:
        return tuple(self._specs.values())

    @property
    def max_concurrent_queries(self) -> int | None:
        return self._max_concurrent_queries

    def _query_slot(self) -> contextlib.AbstractContextManager[object]:
        return self._query_sem if self._query_sem is not None else contextlib.nullcontext()

    def get_spec(self, source: str) -> SourceSpec:
        if source not in self._specs:
            raise ValueError(f"Unsupported source: {source!r}")
        return self._specs[source]

    def list_sources(self) -> tuple[SourceMetadata, ...]:
        return tuple(_spec_to_metadata(spec) for spec in self._specs.values())

    def _resolve_query(self, query: SeriesQuery) -> _ResolvedQuery:
        spec = self.get_spec(query.source)
        level = query.level or spec.default_level
        if level not in spec.valid_levels:
            raise ValueError(f"Unsupported level {level!r} for source {spec.source_id!r}")
        cov_spec = None
        if query.covariate is not None:
            if query.covariate not in spec.covariate_map:
                raise ValueError(f"Unsupported covariate {query.covariate!r} for source {spec.source_id!r}")
            cov_spec = spec.covariate_map[query.covariate]
        if level == "fixed_cohort" and query.cohort_before_utc is None:
            raise ValueError("cohort_before_utc is required for fixed_cohort level")
        if level == "entity" and not query.keys:
            raise ValueError("At least one entity key is required for entity level")
        return _ResolvedQuery(spec, query, level, cov_spec)

    def _get_cached_freshness(self) -> dict[str, SourceFreshnessStats]:
        with self._freshness_lock:
            # Sample fingerprint under `_freshness_lock` so waiting callers never reuse a pre-scan
            # or transient fingerprint and cold concurrent callers share a single scan.
            fp = self._store.fingerprint_observation_store()
            if self._freshness_cache is not None and self._freshness_cache[0] == fp:
                return self._freshness_cache[1]
            with self._query_slot():
                fresh = self._store.inspect_source_freshness(tuple(self._specs))
            self._freshness_cache = (fp, fresh)
            return fresh

    def get_source_bounds(self, source: str) -> tuple[int | None, int | None, int]:
        """Return cached `(earliest_utc, latest_utc, now_utc)` for `source` without scanning Parquet."""
        spec = self.get_spec(source)
        now_utc = to_epoch_utc(self._clock.now_utc())
        stats = self._get_cached_freshness().get(spec.source_id)
        if stats is None:
            return None, None, now_utc
        return stats.earliest_utc, stats.latest_utc, now_utc

    def get_liveness(self) -> LivenessSummary:
        """Return lightweight process liveness without touching DuckDB, Parquet, or SQLite."""
        return LivenessSummary(status="ok", now_utc=to_epoch_utc(self._clock.now_utc()))

    def get_health(self) -> HealthSummary:
        """Return per-source data freshness, row counts, and entity counts."""
        now_utc = to_epoch_utc(self._clock.now_utc())
        fresh_map = self._get_cached_freshness()
        sources: dict[str, SourceFreshness] = {}
        for sid in self._specs:
            st = fresh_map.get(sid)
            earliest, latest = (None, None) if st is None else (st.earliest_utc, st.latest_utc)
            lag = None if latest is None else max(0, now_utc - latest)
            sources[sid] = SourceFreshness(
                sid, earliest, latest, lag, 0 if st is None else st.observation_count, 0 if st is None else st.entity_count
            )
        return HealthSummary(status="ok", now_utc=now_utc, sources=sources)

    def list_entities(self, source: str) -> EntityCatalog:
        """Return grouping levels, available covariates, hierarchy groups, and catalog entities."""
        spec = self.get_spec(source)
        entities = tuple(
            EntityItem(e.entity_id, e.name, e.first_seen_utc, e.last_seen_utc, e.metadata_dict)
            for e in self._store.read_entities(spec.source_id)
        )
        groups_map: dict[str, set[str]] = {h.name: set() for h in spec.hierarchy_levels}
        if spec.hierarchy_levels:
            for entry in self._store.read_entity_hierarchy(spec.source_id):
                if entry.level in groups_map:
                    groups_map[entry.level].add(entry.group_key)
        return EntityCatalog(
            source=spec.source_id, display_name=spec.display_name, timezone=spec.timezone,
            default_level=spec.default_level, levels=_spec_levels(spec), covariates=_spec_covariates(spec),
            groups={k: tuple(sorted(v)) for k, v in groups_map.items()},
            cohort_presets=COHORT_PRESETS if spec.supports_fleet_modes else (), entities=entities,
        )

    def get_series(self, query: SeriesQuery) -> SeriesResponse:
        """Query native or downsampled load time series (with optional covariate)."""
        resolved = self._resolve_query(query)
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=query.start_utc, end_utc=query.end_utc,
            include_covariates=resolved.covariate_spec is not None,
            include_dimensions=(resolved.level == "fixed_cohort"),
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, query.keys, query.start_utc, query.end_utc)
            sql, params = _build_series_sql(resolved, query.bucket_seconds, spans)
            cohort_size = _query_cohort_size(con, resolved)
            rows = con.execute(sql, params).fetchall()
        series = _group_series_rows(rows, cohort_size)
        cov_label = None if resolved.covariate_spec is None else resolved.covariate_spec.label
        return SeriesResponse(
            query.source, query.start_utc, query.end_utc, query.resolved_resolution,
            query.covariate, cov_label, series,
        )

    def explain_series(self, query: SeriesQuery) -> str:
        """Return the DuckDB `EXPLAIN` query plan for `get_series(query)` without executing it."""
        resolved = self._resolve_query(query)
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=query.start_utc, end_utc=query.end_utc,
            include_covariates=resolved.covariate_spec is not None,
            include_dimensions=(resolved.level == "fixed_cohort"),
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, query.keys, query.start_utc, query.end_utc)
            sql, params = _build_series_sql(resolved, query.bucket_seconds, spans)
            row = con.execute(f"EXPLAIN {sql}", params).fetchone()
            assert row is not None
            return str(row[1])

    def get_stats(
        self, query: SeriesQuery, *, anchor_utc: int | None = None, windows: str | Sequence[str] | None = None
    ) -> StatsResponse:
        """Compute exact native 5-minute summary stats across trailing and selected windows."""
        resolved = self._resolve_query(query)
        series_key = resolved.single_series_key()
        anchor = query.end_utc if anchor_utc is None else validate_5m_timestamp(anchor_utc)
        win_ranges = [(lbl, max(0, anchor - span), anchor) for lbl, span in resolve_stats_windows(windows)] + [
            ("selected", query.start_utc, query.end_utc)
        ]
        min_start, max_end = min(w[1] for w in win_ranges), max(w[2] for w in win_ranges)
        key_override = resolved.single_key_override(series_key)
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=min_start, end_utc=max_end,
            include_covariates=False, include_dimensions=(resolved.level == "fixed_cohort"),
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, key_override, min_start, max_end)
            base_sql, base_params = _base_5m_cte(resolved, min_start, max_end, keys_override=key_override, hier_spans=spans)
            # Materialize `_stats_base` once so multi-window UNION ALL avoids re-scanning Parquet.
            con.execute(f"CREATE TEMP TABLE _stats_base AS ({base_sql})", base_params)
            sql, params = _build_stats_union_sql(win_ranges)
            raw = con.execute(sql, params).fetchall()
        return StatsResponse(query.source, series_key, anchor, _build_stats_rows(raw))

    def get_daily_completeness(
        self, source: str, start_utc: int, end_utc: int
    ) -> tuple[DailyCompletenessRow, ...]:
        """Compute per-UTC-day 5m completeness across `[start_utc, end_utc)` for `source`'s default level."""
        query = SeriesQuery(source=source, start_utc=start_utc, end_utc=end_utc)
        resolved = self._resolve_query(query)
        key_override = resolved.single_key_override(resolved.single_series_key())
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=start_utc, end_utc=end_utc,
            include_covariates=False, include_dimensions=False,
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, key_override, start_utc, end_utc)
            base_sql, base_params = _base_5m_cte(resolved, start_utc, end_utc, keys_override=key_override, hier_spans=spans)
            raw = con.execute(
                f"WITH base AS ({base_sql}) "
                "SELECT (timestamp_utc // 86400) * 86400 AS day_utc, COUNT(load_kw), "
                "COALESCE(AVG(active_entities) FILTER (WHERE load_kw IS NOT NULL), 0.0) "
                "FROM base GROUP BY day_utc ORDER BY day_utc",
                base_params,
            ).fetchall()
        return _build_daily_completeness_rows(raw, start_utc, end_utc)

    def get_profile(self, query: SeriesQuery, *, bins: int = 30) -> ProfileResponse:
        """Compute native 5-minute diurnal bands, load duration curve, and histogram."""
        if bins < 1 or bins > 200:
            raise ValueError(f"bins must be in 1..200, got {bins!r}")
        resolved = self._resolve_query(query)
        series_key = resolved.single_series_key()
        tz = resolved.spec.timezone
        key_override = resolved.single_key_override(series_key)
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=query.start_utc, end_utc=query.end_utc,
            include_covariates=False, include_dimensions=(resolved.level == "fixed_cohort"),
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, key_override, query.start_utc, query.end_utc)
            base_sql, params = _base_5m_cte(
                resolved, query.start_utc, query.end_utc, keys_override=key_override, hier_spans=spans
            )
            con.execute(f"CREATE TEMP TABLE _prof_base AS ({base_sql})", params)
            weekday, weekend = _query_diurnal(con, tz)
            duration = _query_duration_curve(con)
            histogram = _query_histogram(con, bins)
        return ProfileResponse(
            query.source, series_key, query.start_utc, query.end_utc, tz,
            weekday, weekend, duration, histogram,
        )


def _build_stats_union_sql(windows: list[tuple[str, int, int]]) -> tuple[str, list[object]]:
    unions: list[str] = []
    params: list[object] = []
    for idx, (lbl, w_start, w_end) in enumerate(windows):
        unions.append(
            f"SELECT {idx} AS ord, ? AS win, ? AS ws, ? AS we, COUNT(load_kw), MIN(load_kw), "
            "quantile_cont(load_kw, 0.05), quantile_cont(load_kw, 0.50), AVG(load_kw), "
            "stddev_pop(load_kw), quantile_cont(load_kw, 0.95), quantile_cont(load_kw, 0.99), "
            "quantile_cont(load_kw, 0.999), MAX(load_kw), "
            "COALESCE(AVG(active_entities) FILTER (WHERE load_kw IS NOT NULL), 0.0) "
            "FROM _stats_base WHERE timestamp_utc >= ? AND timestamp_utc < ?"
        )
        params.extend([lbl, w_start, w_end, w_start, w_end])
    return f"SELECT * FROM ({' UNION ALL '.join(unions)}) ORDER BY ord", params


def _query_diurnal(con: _QueryCon, tz: str) -> tuple[tuple[DiurnalBin, ...], tuple[DiurnalBin, ...]]:
    tz_sql = sql_quote(tz)
    rows = con.execute(
        "WITH v AS (SELECT load_kw, "
        f"EXTRACT(HOUR FROM (to_timestamp(timestamp_utc) AT TIME ZONE '{tz_sql}'))::INTEGER AS hr, "
        f"CASE WHEN EXTRACT(ISODOW FROM (to_timestamp(timestamp_utc) AT TIME ZONE '{tz_sql}')) <= 5 "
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


def _query_duration_curve(con: _QueryCon) -> tuple[DurationPoint, ...]:
    probs = [round(1.0 - p / 100.0, 2) for p in range(101)]
    row = con.execute(
        f"SELECT quantile_cont(load_kw, {probs}) FROM _prof_base WHERE load_kw IS NOT NULL"
    ).fetchone()
    if row is None or row[0] is None:
        return ()
    return tuple(DurationPoint(float(pct), float(val)) for pct, val in enumerate(row[0]))


def _query_histogram(con: _QueryCon, bins: int) -> tuple[HistogramBin, ...]:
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
