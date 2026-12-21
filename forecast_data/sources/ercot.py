from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta

from forecast_data.hygiene import LoadBoundsCleaner, SourceHygienePolicy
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
from forecast_data.sources.ercot_client import ErcotClient
from forecast_data.sources.ercot_common import (
    EARLIEST_ERCOT_DATE,
    ERCOT_DEMAND_ENTITY_ID,
    ERCOT_ENV_VARS,
    ERCOT_ESR_ENTITY_ID,
    ERCOT_SOURCE_ID,
    ERCOT_TZ,
    ErcotAuthError,
    ErcotNotConfiguredError,
    ercot_local_query_window,
    ercot_trading_day_grid_utc,
)

ERCOT_DEMAND_MAX_LOAD_KW = 150_000_000.0
ERCOT_ESR_MIN_LOAD_KW = -50_000_000.0
ERCOT_ESR_MAX_LOAD_KW = 50_000_000.0
ERCOT_HYGIENE = SourceHygienePolicy(
    observation_cleaners=(
        LoadBoundsCleaner(
            min_load_kw=0.0,
            max_load_kw=ERCOT_DEMAND_MAX_LOAD_KW,
            rule_name="ercot_demand_bounds",
            entity_id=ERCOT_DEMAND_ENTITY_ID,
        ),
        LoadBoundsCleaner(
            min_load_kw=ERCOT_ESR_MIN_LOAD_KW,
            max_load_kw=ERCOT_ESR_MAX_LOAD_KW,
            rule_name="ercot_esr_bounds",
            entity_id=ERCOT_ESR_ENTITY_ID,
        ),
    ),
)

ERCOT_SPEC = SourceSpec(
    source_id=ERCOT_SOURCE_ID,
    display_name="ERCOT (5m from 4s ESR)",
    timezone="America/Chicago",
    earliest_date=EARLIEST_ERCOT_DATE,
    covariates=(),
    hierarchy_levels=(
        HierarchyLevel("total", "ERCOT Total", default_key="ERCOT"),
        HierarchyLevel("component", "ERCOT Component"),
    ),
    entity_level_label="ERCOT Series",
    supports_fleet_modes=False,
    supports_live=True,
    supports_reconcile=True,
    allow_public_entity_ids=True,
    default_normalize_by_active_entities=False,
    default_workers=1,
    attribution="ERCOT Public Data (Terms of Use Clause 5)",
    hygiene=ERCOT_HYGIENE,
)

_ENTITY_LABELS = {
    ERCOT_DEMAND_ENTITY_ID: "ERCOT System Demand",
    ERCOT_ESR_ENTITY_ID: "ERCOT ESR Charging",
}


def ercot_catalog() -> CatalogBatch:
    entities = (
        Entity(
            ERCOT_SOURCE_ID, ERCOT_DEMAND_ENTITY_ID, _ENTITY_LABELS[ERCOT_DEMAND_ENTITY_ID],
            metadata=(("metric", "SystemDemand"), ("unit", "kW")),
        ),
        Entity(
            ERCOT_SOURCE_ID, ERCOT_ESR_ENTITY_ID, _ENTITY_LABELS[ERCOT_ESR_ENTITY_ID],
            metadata=(("metric", "ESRChargingMW"), ("unit", "kW")),
        ),
    )
    hierarchy = (
        HierarchyEntry(ERCOT_SOURCE_ID, ERCOT_DEMAND_ENTITY_ID, "total", "ERCOT", EARLIEST_ERCOT_DATE, None, True),
        HierarchyEntry(ERCOT_SOURCE_ID, ERCOT_DEMAND_ENTITY_ID, "component", "System Demand", EARLIEST_ERCOT_DATE, None, True),
        HierarchyEntry(ERCOT_SOURCE_ID, ERCOT_ESR_ENTITY_ID, "component", "ESR Charging", EARLIEST_ERCOT_DATE, None, True),
    )
    return CatalogBatch(entities, hierarchy)


def _iter_dates(start_date: date, end_date: date) -> tuple[date, ...]:
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    span = (end_date - start_date).days + 1
    return tuple(start_date + timedelta(days=i) for i in range(span))


def _resolve_live_start_utc(end_utc: int, ctx: PollContext, default_lookback_minutes: int) -> int:
    lookback = max(ctx.lookback_minutes, 0)
    if ctx.cursor is not None and ctx.cursor.isdigit():
        cursor_start = min(end_utc, max(0, int(ctx.cursor) - ctx.overlap_minutes * 60))
        if lookback > default_lookback_minutes:
            return min(cursor_start, max(0, end_utc - lookback * 60))
        return cursor_start
    return max(0, end_utc - max(lookback, default_lookback_minutes) * 60)


class ErcotSource(DataSource):

    def __init__(
        self,
        client: ErcotClient | None = None,
        *,
        missing_env_vars: Sequence[str] = (),
        default_live_lookback_minutes: int = 30,
        settle_delay_seconds: int = 30,
    ) -> None:
        self._client = client
        self._missing_env_vars = tuple(missing_env_vars)
        self._default_live_lookback_minutes = max(0, default_live_lookback_minutes)
        self._settle_delay_seconds = max(0, settle_delay_seconds)

    @property
    def spec(self) -> SourceSpec:
        return ERCOT_SPEC

    @property
    def is_live_configured(self) -> bool:
        return self._client is not None or bool(self._missing_env_vars)

    @property
    def is_reconcile_configured(self) -> bool:
        return self._client is not None or bool(self._missing_env_vars)

    def _require_client(self) -> ErcotClient:
        if self._client is not None:
            return self._client
        if self._missing_env_vars:
            raise ErcotAuthError(
                f"ERCOT credentials incomplete; set missing env vars: {', '.join(self._missing_env_vars)}"
            )
        raise ErcotNotConfiguredError(
            f"ERCOT client not configured; set {', '.join(ERCOT_ENV_VARS)}"
        )

    def fetch_catalog(self) -> CatalogBatch:
        return ercot_catalog()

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

    def _fetch_day(
        self, day: date, *, quality: Quality, include_entities: frozenset[str] | None = None
    ) -> tuple[SourceBatch, int]:
        client = self._require_client()
        grid = ercot_trading_day_grid_utc(day)
        batch = client.fetch_window(
            f"{day.isoformat()}T00:00:00",
            f"{day.isoformat()}T23:59:59",
            quality=quality,
            start_utc=grid[0],
            end_utc=grid[-1] + INTERVAL_SECONDS,
            expected_timestamps=grid,
            include_entities=include_entities,
        )
        return SourceBatch(batch.observations), batch.sample_count

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        assert isinstance(unit.payload, tuple)
        day, wanted = unit.payload
        batch, _count = self._fetch_day(day, quality=Quality.RECONCILED, include_entities=wanted)
        return batch

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        client = self._require_client()
        end_utc = align_5m_floor(max(0, ctx.now_utc - self._settle_delay_seconds))
        start_utc = _resolve_live_start_utc(end_utc, ctx, self._default_live_lookback_minutes)
        if start_utc >= end_utc:
            return PollBatch(SourceBatch(()), succeeded_items=1, failed_items=0, new_cursor=None)
        local_from, local_to = ercot_local_query_window(start_utc, end_utc)
        wanted = frozenset(ctx.entity_ids) if ctx.entity_ids is not None else None
        batch = client.fetch_window(
            local_from, local_to, quality=Quality.LIVE,
            start_utc=start_utc, end_utc=end_utc, include_entities=wanted,
        )
        if not batch.observations:
            return PollBatch(SourceBatch(()), succeeded_items=1, failed_items=0, new_cursor=None)
        latest_ts = max(o.timestamp_utc for o in batch.observations)
        ids = sorted({o.entity_id for o in batch.observations})
        entities = tuple(Entity(ERCOT_SOURCE_ID, eid, _ENTITY_LABELS.get(eid, eid), last_seen_utc=latest_ts) for eid in ids)
        return PollBatch(
            SourceBatch(batch.observations, (), entities),
            succeeded_items=1, failed_items=0, new_cursor=str(latest_ts),
        )

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        if days_back <= 0:
            return ()
        today_ct = now_utc.astimezone(ERCOT_TZ).date()
        units: list[ReconcileUnit] = []
        for offset in range(days_back, 0, -1):
            day = today_ct - timedelta(days=offset)
            if day < EARLIEST_ERCOT_DATE:
                continue
            grid = ercot_trading_day_grid_utc(day)
            units.append(ReconcileUnit(
                day.isoformat(), day, grid[0], grid[-1] + INTERVAL_SECONDS,
                backfill_scope="backfill_day", backfill_cursor_key=day.isoformat(),
            ))
        return tuple(units)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        batch, sample_count = self._fetch_day(unit.trading_date, quality=Quality.RECONCILED)
        if sample_count == 0 or not batch.observations:
            return None
        return batch
