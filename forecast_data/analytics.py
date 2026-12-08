"""Source-agnostic analytical query engine over unified DuckDB/Parquet + SQLite views.

User docs:
    Construct `AnalyticsService(store, clock, specs, max_concurrent_queries=None)`
    with the active `SourceSpec` definitions (e.g. from `default_source_specs()`)
    to list source metadata (`list_sources`), query fingerprint-cached data
    freshness (`get_health`, `get_source_bounds`), entity/hierarchy catalogs
    (`list_entities`), native or downsampled time series with optional
    covariates (`get_series`), single-pass native 5-minute summary statistics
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
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import duckdb

from forecast_data.boundaries.clock import Clock
from forecast_data.models import (
    INTERVAL_SECONDS,
    CovariateSpec,
    HierarchyEntry,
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

_QueryCon = duckdb.DuckDBPyConnection | ScopedDuckDbConnection

RESOLUTION_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "1d": 86400}
AUTO_5M_MAX_SPAN = 14 * 86400
AUTO_1H_MAX_SPAN = 90 * 86400
DEFAULT_STATS_WINDOWS: tuple[tuple[str, int], ...] = (("24h", 86400), ("7d", 7 * 86400))
EXTENDED_STATS_WINDOWS: tuple[tuple[str, int], ...] = (
    ("24h", 86400), ("7d", 7 * 86400), ("30d", 30 * 86400), ("90d", 90 * 86400), ("1y", 365 * 86400),
)
STATS_WINDOWS: tuple[tuple[str, int], ...] = EXTENDED_STATS_WINDOWS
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


@dataclass(frozen=True, slots=True)
class ResolvedHierarchySpan:
    """Disjoint half-open UTC `[eff_start_utc, eff_end_utc)` entity-to-group mapping."""
    entity_id: str
    group_key: str
    eff_start_utc: int
    eff_end_utc: int


def _in_placeholders(keys: Sequence[str]) -> str:
    return ", ".join("?" for _ in keys)


def _local_midnight_utc(day: date, zone: ZoneInfo) -> int:
    return int(datetime(day.year, day.month, day.day, 0, 0, tzinfo=zone, fold=0).timestamp())


def _clip_entry_to_window(
    entry: HierarchyEntry, zone: ZoneInfo, win_start_date: date, win_end_date: date, start_utc: int, end_utc: int
) -> tuple[int, int] | None:
    if not entry.include_in_parent_rollup or entry.start_date > win_end_date:
        return None
    if entry.end_date is not None and entry.end_date < win_start_date:
        return None
    lo = start_utc if entry.start_date <= win_start_date else max(start_utc, _local_midnight_utc(entry.start_date, zone))
    hi = (
        end_utc
        if (entry.end_date is None or entry.end_date >= win_end_date)
        else min(end_utc, _local_midnight_utc(entry.end_date + timedelta(days=1), zone))
    )
    return (lo, hi) if lo < hi else None


def _resolve_entity_spans(
    entity_id: str, candidates: list[tuple[date, str, int, int]], start_utc: int, end_utc: int
) -> list[ResolvedHierarchySpan]:
    # Precedence matches `ORDER BY start_date DESC, group_key ASC`; higher-priority rows claim UTC slices first.
    ordered = sorted(candidates, key=lambda c: (-c[0].toordinal(), c[1]))
    uncovered: list[tuple[int, int]] = [(start_utc, end_utc)]
    won: list[ResolvedHierarchySpan] = []
    for _, group_key, c_lo, c_hi in ordered:
        if not uncovered:
            break
        next_uncovered: list[tuple[int, int]] = []
        for u_lo, u_hi in uncovered:
            ov_lo, ov_hi = max(c_lo, u_lo), min(c_hi, u_hi)
            if ov_lo < ov_hi:
                won.append(ResolvedHierarchySpan(entity_id, group_key, ov_lo, ov_hi))
                if u_lo < ov_lo:
                    next_uncovered.append((u_lo, ov_lo))
                if ov_hi < u_hi:
                    next_uncovered.append((ov_hi, u_hi))
            else:
                next_uncovered.append((u_lo, u_hi))
        uncovered = next_uncovered
    return sorted(won, key=lambda s: s.eff_start_utc)


def resolve_hierarchy_intervals(
    entries: Sequence[HierarchyEntry], *, tz: str, start_utc: int, end_utc: int, keys: Sequence[str] = ()
) -> tuple[ResolvedHierarchySpan, ...]:
    """Resolve effective-dated hierarchy entries into guaranteed-disjoint UTC spans over `[start_utc, end_utc)`."""
    if start_utc >= end_utc or not entries:
        return ()
    zone = ZoneInfo(tz)
    win_start_date = datetime.fromtimestamp(start_utc, tz=zone).date()
    win_end_date = datetime.fromtimestamp(end_utc - 1, tz=zone).date()
    by_entity: dict[str, list[tuple[date, str, int, int]]] = defaultdict(list)
    for entry in entries:
        clipped = _clip_entry_to_window(entry, zone, win_start_date, win_end_date, start_utc, end_utc)
        if clipped is not None:
            by_entity[entry.entity_id].append((entry.start_date, entry.group_key, clipped[0], clipped[1]))
    key_set = set(keys)
    spans: list[ResolvedHierarchySpan] = []
    for entity_id in sorted(by_entity):
        for span in _resolve_entity_spans(entity_id, by_entity[entity_id], start_utc, end_utc):
            if not key_set or span.group_key in key_set:
                spans.append(span)
    return tuple(spans)


def _prepare_hier_map(
    con: _QueryCon, store: DuckDbParquetStore, spec: SourceSpec, level: str,
    keys: tuple[str, ...], start_utc: int, end_utc: int,
) -> tuple[ResolvedHierarchySpan, ...]:
    filter_keys = keys if (keys and spec.hierarchy_level_map[level].default_key is None) else ()
    entries = store.read_entity_hierarchy(spec.source_id, level=level)
    spans = resolve_hierarchy_intervals(entries, tz=spec.timezone, start_utc=start_utc, end_utc=end_utc, keys=filter_keys)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _hier_map "
        "(entity_id VARCHAR, group_key VARCHAR, eff_start_utc BIGINT, eff_end_utc BIGINT)"
    )
    if spans:
        con.executemany(
            "INSERT INTO _hier_map VALUES (?, ?, ?, ?)",
            [(s.entity_id, s.group_key, s.eff_start_utc, s.eff_end_utc) for s in spans],
        )
    return spans


def _maybe_prepare_hier_map(
    con: _QueryCon, store: DuckDbParquetStore, resolved: _ResolvedQuery,
    keys: tuple[str, ...], start_utc: int, end_utc: int,
) -> tuple[ResolvedHierarchySpan, ...]:
    if not resolved.is_hierarchy:
        return ()
    return _prepare_hier_map(con, store, resolved.spec, resolved.level, keys, start_utc, end_utc)


def _hier_join_clauses(
    spans: Sequence[ResolvedHierarchySpan], start_utc: int, end_utc: int, *, keyed: bool
) -> tuple[str, str, list[object]]:
    full_window = all(s.eff_start_utc == start_utc and s.eff_end_utc == end_utc for s in spans)
    join_sql = (
        "JOIN _hier_map h ON o.entity_id = h.entity_id"
        if full_window
        else "JOIN _hier_map h ON o.entity_id = h.entity_id AND o.timestamp_utc >= h.eff_start_utc AND o.timestamp_utc < h.eff_end_utc"
    )
    if not keyed:
        return join_sql, "", []
    entity_ids = sorted({s.entity_id for s in spans})
    return join_sql, f"AND o.entity_id IN ({_in_placeholders(entity_ids)}) ", list(entity_ids)


def _hier_obs_cte(
    spec: SourceSpec, spans: Sequence[ResolvedHierarchySpan], start_utc: int, end_utc: int, *, keyed: bool
) -> tuple[str, list[object]]:
    if not spans:
        return (
            "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS group_key, "
            "CAST(NULL AS DOUBLE) AS load_kw, CAST(0 AS BIGINT) AS active_entities WHERE FALSE"
        ), []
    join_sql, ent_where, ent_params = _hier_join_clauses(spans, start_utc, end_utc, keyed=keyed)
    # `(source, entity_id, timestamp_utc)` is unique and `_hier_map` spans are disjoint, so COUNT(*) is exact.
    return (
        f"SELECT o.timestamp_utc, h.group_key, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing) AS load_kw, "
        f"COUNT(*) FILTER (WHERE NOT o.is_missing) AS active_entities "
        f"FROM v_observations o {join_sql} "
        f"WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? {ent_where}"
        "GROUP BY o.timestamp_utc, h.group_key"
    ), [spec.source_id, start_utc, end_utc, *ent_params]


def _base_5m_cte(
    resolved: _ResolvedQuery, start_utc: int, end_utc: int, *,
    keys_override: tuple[str, ...] | None = None, hier_spans: Sequence[ResolvedHierarchySpan] = (),
) -> tuple[str, list[object]]:
    spec, level = resolved.spec, resolved.level
    keys = resolved.query.keys if keys_override is None else keys_override
    if level == "entity":
        return (
            "SELECT timestamp_utc, entity_id AS group_key, SUM(load_kw) FILTER (WHERE NOT is_missing) AS load_kw, "
            "COUNT(*) FILTER (WHERE NOT is_missing) AS active_entities "
            "FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            f"AND entity_id IN ({_in_placeholders(keys)}) GROUP BY timestamp_utc, entity_id"
        ), [spec.source_id, start_utc, end_utc, *keys]
    if level == "fixed_cohort":
        assert resolved.query.cohort_before_utc is not None
        return (
            "SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, SUM(o.load_kw) FILTER (WHERE NOT o.is_missing) AS load_kw, "
            "COUNT(*) FILTER (WHERE NOT o.is_missing) AS active_entities "
            "FROM v_observations o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        ), [spec.source_id, start_utc, end_utc, resolved.query.cohort_before_utc]
    if level in ("fleet_total", "per_active_mean"):
        agg = "AVG(load_kw)" if level == "per_active_mean" else "SUM(load_kw)"
        return (
            f"SELECT timestamp_utc, '{level}' AS group_key, {agg} FILTER (WHERE NOT is_missing) AS load_kw, "
            "COUNT(*) FILTER (WHERE NOT is_missing) AS active_entities "
            "FROM v_observations WHERE source = ? AND timestamp_utc >= ? AND timestamp_utc < ? GROUP BY timestamp_utc"
        ), [spec.source_id, start_utc, end_utc]
    return _hier_obs_cte(spec, hier_spans, start_utc, end_utc, keyed=bool(resolved.hier_filter_keys(keys)))


def _hier_cov_cte(
    resolved: _ResolvedQuery, spans: Sequence[ResolvedHierarchySpan], agg: str
) -> tuple[str, list[object]]:
    assert resolved.covariate_spec is not None
    spec, q, cov = resolved.spec, resolved.query, resolved.covariate_spec
    if not spans:
        return (
            "SELECT CAST(NULL AS BIGINT) AS timestamp_utc, CAST(NULL AS VARCHAR) AS group_key, "
            "CAST(NULL AS DOUBLE) AS cov_val WHERE FALSE"
        ), []
    keyed = bool(resolved.hier_filter_keys(q.keys))
    join_sql, ent_where, ent_params = _hier_join_clauses(spans, q.start_utc, q.end_utc, keyed=keyed)
    return (
        f"SELECT o.timestamp_utc, h.group_key, {agg}(o.value) AS cov_val "
        f"FROM v_covariates o {join_sql} "
        f"WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? {ent_where}"
        "GROUP BY o.timestamp_utc, h.group_key"
    ), [spec.source_id, cov.name, q.start_utc, q.end_utc, *ent_params]


def _covariate_cte(
    resolved: _ResolvedQuery, *, hier_spans: Sequence[ResolvedHierarchySpan] = ()
) -> tuple[str, list[object]]:
    assert resolved.covariate_spec is not None
    spec, q, level, cov = resolved.spec, resolved.query, resolved.level, resolved.covariate_spec
    # Per-active-site mean averages additive kW covariates so they remain on a per-site scale.
    agg = "AVG" if (cov.rollup == RollupAgg.AVG or level == "per_active_mean") else "SUM"
    if level == "entity":
        return (
            f"SELECT timestamp_utc, entity_id AS group_key, {agg}(value) AS cov_val FROM v_covariates "
            "WHERE source = ? AND name = ? AND timestamp_utc >= ? AND timestamp_utc < ? "
            f"AND entity_id IN ({_in_placeholders(q.keys)}) GROUP BY timestamp_utc, entity_id"
        ), [spec.source_id, cov.name, q.start_utc, q.end_utc, *q.keys]
    if level == "fixed_cohort":
        assert q.cohort_before_utc is not None
        return (
            f"SELECT o.timestamp_utc, 'fixed_cohort' AS group_key, {agg}(o.value) AS cov_val "
            "FROM v_covariates o JOIN v_entities e ON o.source = e.source AND o.entity_id = e.entity_id "
            "WHERE o.source = ? AND o.name = ? AND o.timestamp_utc >= ? AND o.timestamp_utc < ? "
            "AND e.first_seen_utc IS NOT NULL AND e.first_seen_utc < ? GROUP BY o.timestamp_utc"
        ), [spec.source_id, cov.name, q.start_utc, q.end_utc, q.cohort_before_utc]
    if level in ("fleet_total", "per_active_mean"):
        return (
            f"SELECT timestamp_utc, '{level}' AS group_key, {agg}(value) AS cov_val FROM v_covariates "
            "WHERE source = ? AND name = ? AND timestamp_utc >= ? AND timestamp_utc < ? GROUP BY timestamp_utc"
        ), [spec.source_id, cov.name, q.start_utc, q.end_utc]
    return _hier_cov_cte(resolved, hier_spans, agg)


def _query_cohort_size(con: _QueryCon, resolved: _ResolvedQuery) -> int | None:
    if resolved.level != "fixed_cohort":
        return None
    row = con.execute(
        "SELECT COUNT(entity_id) FROM v_entities WHERE source = ? "
        "AND first_seen_utc IS NOT NULL AND first_seen_utc < ?",
        [resolved.spec.source_id, resolved.query.cohort_before_utc],
    ).fetchone()
    return 0 if row is None else int(row[0])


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
        if max_concurrent_queries is not None and (
            isinstance(max_concurrent_queries, bool) or not isinstance(max_concurrent_queries, int) or max_concurrent_queries < 1
        ):
            raise ValueError(f"max_concurrent_queries must be a positive int, got {max_concurrent_queries!r}")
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
        bucket_s = query.bucket_seconds
        with self._query_slot(), self._store.open_query_connection(
            source=query.source, start_utc=query.start_utc, end_utc=query.end_utc,
            include_covariates=resolved.covariate_spec is not None,
            include_dimensions=(resolved.level == "fixed_cohort"),
        ) as con:
            spans = _maybe_prepare_hier_map(con, self._store, resolved, query.keys, query.start_utc, query.end_utc)
            base_sql, params = _base_5m_cte(resolved, query.start_utc, query.end_utc, hier_spans=spans)
            if resolved.covariate_spec is not None:
                cov_sql, cov_params = _covariate_cte(resolved, hier_spans=spans)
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
            cohort_size = _query_cohort_size(con, resolved)
            rows = con.execute(sql, params).fetchall()
        grouped: dict[str, list[SeriesPoint]] = defaultdict(list)
        for r in rows:
            grouped[str(r[0])].append(SeriesPoint(int(r[1]), r[2], r[3], r[4], float(r[5] or 0.0), r[6]))
        series = tuple(NamedSeries(k, tuple(pts), cohort_size) for k, pts in grouped.items())
        cov_label = None if resolved.covariate_spec is None else resolved.covariate_spec.label
        return SeriesResponse(
            query.source, query.start_utc, query.end_utc, query.resolved_resolution,
            query.covariate, cov_label, series,
        )

    def get_stats(
        self, query: SeriesQuery, *, anchor_utc: int | None = None, windows: str | Sequence[str] | None = None
    ) -> StatsResponse:
        """Compute exact native 5-minute summary stats across trailing and selected windows."""
        resolved = self._resolve_query(query)
        series_key = resolved.single_series_key()
        anchor = query.end_utc if anchor_utc is None else validate_5m_timestamp(anchor_utc)
        win_defs = resolve_stats_windows(windows)
        win_ranges = [(lbl, max(0, anchor - span), anchor) for lbl, span in win_defs] + [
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
        rows = tuple(
            StatsRow(
                str(r[1]), int(r[2]), int(r[3]), max(1, (int(r[3]) - int(r[2])) // INTERVAL_SECONDS),
                int(r[4]), r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], float(r[14] or 0.0),
            )
            for r in raw
        )
        return StatsResponse(query.source, series_key, anchor, rows)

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
    tz_sql = tz.replace("'", "''")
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
