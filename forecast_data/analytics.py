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

from dataclasses import dataclass

from forecast_data.models import Source, validate_5m_timestamp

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
