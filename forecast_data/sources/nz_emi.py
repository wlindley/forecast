from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta

import requests

from forecast_data.hygiene import (
    LoadBoundsCleaner,
    SourceHygienePolicy,
    TrailingCoverageGuard,
)
from forecast_data.models import (
    INTERVAL_SECONDS,
    CatalogBatch,
    CovariateSpec,
    Entity,
    HierarchyEntry,
    HierarchyLevel,
    RollupAgg,
    SourceBatch,
    SourceSpec,
    align_5m_floor,
)
from forecast_data.sources.base import (
    BackfillPlan,
    BackfillUnit,
    DataSource,
    PollBatch,
    PollContext,
    ReconcileUnit,
)
from forecast_data.sources.nz_emi_common import NZ_SOURCE_ID, NZ_TZ, NzHierarchyRow
from forecast_data.sources.nz_emi_hist import (
    EARLIEST_DISPATCH_DATE,
    NzEmiHistoricalClient,
    nz_trading_day_grid_utc,
)
from forecast_data.sources.nz_emi_live import NzEmiAuthError, NzEmiLiveClient

NZ_EMI_MIN_LOAD_KW = -2_000_000.0
NZ_EMI_MAX_LOAD_KW = 2_000_000.0
NZ_EMI_MIN_COVERAGE_RATIO = 0.85
NZ_EMI_MIN_REFERENCE_ENTITIES = 50
NZ_EMI_MIN_REGION_REFERENCE_ENTITIES = 2
NZ_EMI_LOAD_CLEANER = LoadBoundsCleaner(min_load_kw=NZ_EMI_MIN_LOAD_KW, max_load_kw=NZ_EMI_MAX_LOAD_KW)
NZ_EMI_COVERAGE_GUARD = TrailingCoverageGuard(
    levels=("total", "island"),
    min_coverage_ratio=NZ_EMI_MIN_COVERAGE_RATIO,
    min_reference_entities=NZ_EMI_MIN_REFERENCE_ENTITIES,
)
NZ_EMI_REGION_COVERAGE_GUARD = TrailingCoverageGuard(
    levels=("region",),
    min_coverage_ratio=NZ_EMI_MIN_COVERAGE_RATIO,
    min_reference_entities=NZ_EMI_MIN_REGION_REFERENCE_ENTITIES,
    rule_name="region_trailing_coverage",
)
NZ_EMI_HYGIENE = SourceHygienePolicy(
    observation_cleaners=(NZ_EMI_LOAD_CLEANER,),
    series_guards=(NZ_EMI_COVERAGE_GUARD, NZ_EMI_REGION_COVERAGE_GUARD),
)

NZ_EMI_SPEC = SourceSpec(
    source_id=NZ_SOURCE_ID,
    display_name="NZ EMI (5m RTD GXP)",
    timezone="Pacific/Auckland",
    earliest_date=EARLIEST_DISPATCH_DATE,
    covariates=(
        CovariateSpec("generation_kw", "Generation (kW)", RollupAgg.SUM, plot_enabled=True),
        CovariateSpec("price_nzd_per_mwh", "Price (NZD/MWh)", RollupAgg.AVG, plot_enabled=True),
        CovariateSpec("is_dead", "Dead Flag", RollupAgg.AVG, plot_enabled=False),
        CovariateSpec("is_disconnected", "Disconnected Flag", RollupAgg.AVG, plot_enabled=False),
    ),
    hierarchy_levels=(
        HierarchyLevel("total", "NZ Total", default_key="NZ"),
        HierarchyLevel("island", "Island"),
        HierarchyLevel("region", "Region"),
        HierarchyLevel("network", "Network / Utility"),
    ),
    entity_level_label="GXP / POC",
    supports_fleet_modes=False,
    supports_live=True,
    supports_reconcile=True,
    allow_public_entity_ids=True,
    default_normalize_by_active_entities=False,
    default_workers=4,
    attribution="New Zealand Electricity Authority (EMI)",
    hygiene=NZ_EMI_HYGIENE,
)


def _merge_hierarchy_entry(existing: HierarchyEntry | None, candidate: HierarchyEntry) -> HierarchyEntry:
    if existing is None:
        return candidate
    include = existing.include_in_parent_rollup or candidate.include_in_parent_rollup
    end = None if (existing.end_date is None or candidate.end_date is None) else max(existing.end_date, candidate.end_date)
    return HierarchyEntry(
        candidate.source, candidate.entity_id, candidate.level, candidate.group_key,
        candidate.start_date, end, include,
    )


def nsp_rows_to_catalog(rows: Sequence[NzHierarchyRow]) -> CatalogBatch:
    entities: dict[str, Entity] = {}
    hier: dict[tuple[str, str, date, str], HierarchyEntry] = {}
    for row in rows:
        if row.poc not in entities:
            entities[row.poc] = Entity(
                NZ_SOURCE_ID, row.poc, f"{row.poc} ({row.region})",
                metadata=(("island", row.island.value), ("network", row.network), ("region", row.region)),
            )
        for level, gkey in (("total", "NZ"), ("island", row.island.value), ("region", row.region), ("network", row.network)):
            entry = HierarchyEntry(
                NZ_SOURCE_ID, row.poc, level, gkey, row.start_date, row.end_date, row.include_in_parent_rollup,
            )
            pk = (row.poc, level, row.start_date, gkey)
            hier[pk] = _merge_hierarchy_entry(hier.get(pk), entry)
    sorted_hier = tuple(sorted(hier.values(), key=lambda h: (h.entity_id, h.level, h.start_date, h.group_key)))
    return CatalogBatch(tuple(entities.values()), sorted_hier)


def _iter_dates(start_date: date, end_date: date) -> tuple[date, ...]:
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    span = (end_date - start_date).days + 1
    return tuple(start_date + timedelta(days=i) for i in range(span))


def _resolve_live_start_utc(now_aligned: int, ctx: PollContext, default_lookback_minutes: int) -> int:
    lookback_minutes = max(ctx.lookback_minutes, 0)
    if ctx.cursor is not None and ctx.cursor.isdigit():
        cursor_start = min(now_aligned, max(0, int(ctx.cursor) - ctx.overlap_minutes * 60))
        if lookback_minutes > default_lookback_minutes:
            return min(cursor_start, max(0, now_aligned - lookback_minutes * 60))
        return cursor_start
    return max(0, now_aligned - max(lookback_minutes, default_lookback_minutes) * 60)


class NzEmiSource(DataSource):

    def __init__(
        self,
        hist: NzEmiHistoricalClient,
        live: NzEmiLiveClient | None = None,
        *,
        default_live_lookback_minutes: int = 60,
    ) -> None:
        self._hist = hist
        self._live = live
        self._default_live_lookback_minutes = default_live_lookback_minutes

    @property
    def spec(self) -> SourceSpec:
        return NZ_EMI_SPEC

    @property
    def is_live_configured(self) -> bool:
        return self._live is not None

    def fetch_catalog(self) -> CatalogBatch:
        return nsp_rows_to_catalog(self._hist.fetch_nsp_table())

    def plan_backfill(
        self,
        start_date: date,
        end_date: date,
        *,
        entity_ids: Sequence[str] | None = None,
        workers: int = 1,
        known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan:
        del workers, known_entities
        wanted = frozenset(entity_ids) if entity_ids is not None else None
        units = tuple(BackfillUnit(day.isoformat(), (day, wanted)) for day in _iter_dates(start_date, end_date))
        return BackfillPlan("backfill_day", units)

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        assert isinstance(unit.payload, tuple)
        day, wanted = unit.payload
        batch = self._hist.fetch_dispatch_day(day)
        if wanted is None:
            return SourceBatch(batch.observations, batch.covariates)
        obs = tuple(o for o in batch.observations if o.entity_id in wanted)
        covs = tuple(c for c in batch.covariates if c.entity_id in wanted)
        return SourceBatch(obs, covs)

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        if self._live is None:
            raise NzEmiAuthError("NZ EMI live client not configured (set NZ_EMI_API_KEY)")
        now_aligned = align_5m_floor(ctx.now_utc)
        start_utc = _resolve_live_start_utc(now_aligned, ctx, self._default_live_lookback_minutes)
        batch = self._live.fetch_window(start_utc, now_aligned + INTERVAL_SECONDS, workers=ctx.workers)
        if not batch.observations:
            return PollBatch(SourceBatch((), ()), succeeded_items=1, failed_items=0, new_cursor=None)
        latest_ts = max(o.timestamp_utc for o in batch.observations)
        pocs = sorted({o.entity_id for o in batch.observations})
        entities = tuple(Entity(NZ_SOURCE_ID, poc, poc, last_seen_utc=latest_ts) for poc in pocs)
        return PollBatch(
            SourceBatch(batch.observations, batch.covariates, entities),
            succeeded_items=1, failed_items=0, new_cursor=str(latest_ts),
        )

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        if days_back <= 0:
            return ()
        today_nz = now_utc.astimezone(NZ_TZ).date()
        units: list[ReconcileUnit] = []
        for offset in range(days_back, 0, -1):
            day = today_nz - timedelta(days=offset)
            grid = nz_trading_day_grid_utc(day)
            units.append(ReconcileUnit(
                day.isoformat(), day, grid[0], grid[-1] + INTERVAL_SECONDS,
                backfill_scope="backfill_day", backfill_cursor_key=day.isoformat(),
            ))
        return tuple(units)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        try:
            batch = self._hist.fetch_dispatch_day(unit.trading_date)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        return SourceBatch(batch.observations, batch.covariates)
