from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta

import requests

from forecast_data.hygiene import LoadBoundsCleaner, SourceHygienePolicy, TrailingCoverageGuard
from forecast_data.models import (
    INTERVAL_SECONDS,
    CatalogBatch,
    Entity,
    HierarchyEntry,
    HierarchyLevel,
    Quality,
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
from forecast_data.sources.nyiso_client import NyisoClient
from forecast_data.sources.nyiso_common import (
    NYISO_EARLIEST_DATE,
    NYISO_SOURCE_ID,
    NYISO_TOTAL_KEY,
    NYISO_TZ,
    NYISO_ZONES,
    NYISO_ZONES_BY_NAME,
    nyiso_trading_day_grid_utc,
)

NYISO_MIN_LOAD_KW = -2_000_000.0
NYISO_MAX_LOAD_KW = 25_000_000.0
NYISO_MIN_COVERAGE_RATIO = 0.95
NYISO_MIN_REFERENCE_ENTITIES = len(NYISO_ZONES)
NYISO_LOAD_CLEANER = LoadBoundsCleaner(min_load_kw=NYISO_MIN_LOAD_KW, max_load_kw=NYISO_MAX_LOAD_KW)
NYISO_COVERAGE_GUARD = TrailingCoverageGuard(
    levels=("total",),
    min_coverage_ratio=NYISO_MIN_COVERAGE_RATIO,
    min_reference_entities=NYISO_MIN_REFERENCE_ENTITIES,
)
NYISO_HYGIENE = SourceHygienePolicy(observation_cleaners=(NYISO_LOAD_CLEANER,), series_guards=(NYISO_COVERAGE_GUARD,))

NYISO_SPEC = SourceSpec(
    source_id=NYISO_SOURCE_ID,
    display_name="NYISO (5m Real-Time Load)",
    timezone="America/New_York",
    earliest_date=NYISO_EARLIEST_DATE,
    covariates=(),
    hierarchy_levels=(
        HierarchyLevel("total", "NYCA Total", default_key=NYISO_TOTAL_KEY),
        HierarchyLevel("zone", "Load Zone"),
    ),
    entity_level_label="Load Zone",
    supports_fleet_modes=False,
    supports_live=True,
    supports_reconcile=True,
    allow_public_entity_ids=True,
    default_normalize_by_active_entities=False,
    default_workers=4,
    attribution="New York Independent System Operator (NYISO)",
    hygiene=NYISO_HYGIENE,
)


def nyiso_catalog() -> CatalogBatch:
    entities = tuple(
        Entity(
            NYISO_SOURCE_ID,
            z.name,
            z.display_name,
            metadata=(("ptid", z.ptid), ("zone", z.name)),
        )
        for z in NYISO_ZONES
    )
    hierarchy: list[HierarchyEntry] = []
    for z in NYISO_ZONES:
        hierarchy.append(
            HierarchyEntry(NYISO_SOURCE_ID, z.name, "total", NYISO_TOTAL_KEY, NYISO_EARLIEST_DATE, None, True)
        )
        hierarchy.append(
            HierarchyEntry(NYISO_SOURCE_ID, z.name, "zone", z.name, NYISO_EARLIEST_DATE, None, True)
        )
    return CatalogBatch(entities, tuple(hierarchy))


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


class NyisoSource(DataSource):

    def __init__(self, client: NyisoClient, *, default_live_lookback_minutes: int = 60) -> None:
        self._client = client
        self._default_live_lookback_minutes = default_live_lookback_minutes

    @property
    def spec(self) -> SourceSpec:
        return NYISO_SPEC

    def fetch_catalog(self) -> CatalogBatch:
        return nyiso_catalog()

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
        batch = self._client.fetch_day(
            day, quality=Quality.RECONCILED, include_entities=wanted, fill_missing_grid=True
        )
        return SourceBatch(batch.observations)

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        now_aligned = align_5m_floor(ctx.now_utc)
        start_utc = _resolve_live_start_utc(now_aligned, ctx, self._default_live_lookback_minutes)
        wanted = frozenset(ctx.entity_ids) if ctx.entity_ids is not None else None
        batch = self._client.fetch_live_window(
            start_utc, now_aligned + INTERVAL_SECONDS, include_entities=wanted
        )
        if not batch.observations:
            return PollBatch(SourceBatch((), ()), succeeded_items=1, failed_items=0, new_cursor=None)
        latest_ts = max(o.timestamp_utc for o in batch.observations)
        zone_names = sorted({o.entity_id for o in batch.observations})
        entities = tuple(
            Entity(
                NYISO_SOURCE_ID,
                name,
                NYISO_ZONES_BY_NAME[name].display_name,
                metadata=(("ptid", NYISO_ZONES_BY_NAME[name].ptid), ("zone", name)),
                last_seen_utc=latest_ts,
            )
            for name in zone_names
        )
        return PollBatch(
            SourceBatch(batch.observations, (), entities),
            succeeded_items=1,
            failed_items=0,
            new_cursor=str(latest_ts),
        )

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        if days_back <= 0:
            return ()
        today_et = now_utc.astimezone(NYISO_TZ).date()
        units: list[ReconcileUnit] = []
        for offset in range(days_back, 0, -1):
            day = today_et - timedelta(days=offset)
            grid = nyiso_trading_day_grid_utc(day)
            units.append(ReconcileUnit(
                day.isoformat(), day, grid[0], grid[-1] + INTERVAL_SECONDS,
                backfill_scope="backfill_day", backfill_cursor_key=day.isoformat(),
            ))
        return tuple(units)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        try:
            batch = self._client.fetch_day(
                unit.trading_date, quality=Quality.RECONCILED, fill_missing_grid=True
            )
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        return SourceBatch(batch.observations)
