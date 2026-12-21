from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlencode

import requests

from forecast_common.validation import require_pos_int
from forecast_data.boundaries.http import HttpClient
from forecast_data.hygiene import (
    BatchFailurePolicy,
    LoadBoundsCleaner,
    SourceHygienePolicy,
    TrailingCoverageGuard,
)
from forecast_data.models import (
    INTERVAL_SECONDS,
    CatalogBatch,
    Covariate,
    CovariateSpec,
    Entity,
    Observation,
    Quality,
    RollupAgg,
    SourceBatch,
    SourceSpec,
    align_5m_ceil,
    align_5m_floor,
    to_epoch_utc,
    utc_grid_5m,
    validate_5m_timestamp,
    w_to_kw,
)
from forecast_data.sources.base import (
    BackfillPlan,
    BackfillUnit,
    DataSource,
    PollBatch,
    PollContext,
    ReconcileUnit,
)

HEATPUMP_SOURCE_ID = "heatpump"
EARLIEST_HEATPUMP_DATE = date(2020, 9, 10)
DEFAULT_BASE_URL = "https://heatpumpmonitor.org"
DEFAULT_CHUNK_DAYS = 30
HEATPUMP_MIN_LOAD_KW = -0.1
HEATPUMP_MAX_LOAD_KW = 25.0
HEATPUMP_RECONCILE_WORKERS = 2
HEATPUMP_LOAD_CLEANER = LoadBoundsCleaner(min_load_kw=HEATPUMP_MIN_LOAD_KW, max_load_kw=HEATPUMP_MAX_LOAD_KW)
HEATPUMP_COVERAGE_GUARD = TrailingCoverageGuard(levels=("fleet_total", "fixed_cohort"))
HEATPUMP_HYGIENE = SourceHygienePolicy(
    observation_cleaners=(HEATPUMP_LOAD_CLEANER,),
    series_guards=(HEATPUMP_COVERAGE_GUARD,),
    poll_failure_policy=BatchFailurePolicy(),
    reconcile_failure_policy=BatchFailurePolicy(),
)
TARGET_FEED = "heatpump_elec"
COVARIATE_FEEDS = ("immersion_elec", "heatpump_heat", "heatpump_outsideT", "heatpump_roomT")
REQUESTED_FEEDS = (TARGET_FEED, *COVARIATE_FEEDS)
_COV_FEED_MAP: tuple[tuple[str, str, bool], ...] = (
    ("immersion_elec", "immersion_kw", True),
    ("heatpump_heat", "heat_kw", True),
    ("heatpump_outsideT", "outside_temp_c", False),
    ("heatpump_roomT", "room_temp_c", False),
)
HEATPUMP_SPEC = SourceSpec(
    source_id=HEATPUMP_SOURCE_ID,
    display_name="HeatpumpMonitor.org",
    timezone="UTC",
    earliest_date=EARLIEST_HEATPUMP_DATE,
    covariates=(
        CovariateSpec("immersion_kw", "Immersion (kW)", RollupAgg.SUM),
        CovariateSpec("heat_kw", "Heat Output (kW)", RollupAgg.SUM),
        CovariateSpec("outside_temp_c", "Outside Temp (°C)", RollupAgg.AVG),
        CovariateSpec("room_temp_c", "Room Temp (°C)", RollupAgg.AVG),
    ),
    hierarchy_levels=(),
    entity_level_label="Individual System",
    supports_fleet_modes=True,
    supports_live=True,
    supports_reconcile=True,
    default_normalize_by_active_entities=True,
    default_workers=4,
    attribution="HeatpumpMonitor.org / OpenEnergyMonitor",
    hygiene=HEATPUMP_HYGIENE,
)
_CATALOG_META_KEYS = (
    "location", "hp_manufacturer", "hp_model", "hp_type", "hp_output",
    "floor_area", "heat_loss", "property", "electricity_tariff",
    "latitude", "longitude", "solar_pv_generation", "battery_storage_capacity",
)


@dataclass(frozen=True)
class HeatpumpFeedInfo:
    name: str
    start_utc: int
    end_utc: int
    interval_s: float | None = None
    unit: str | None = None


@dataclass(frozen=True)
class HeatpumpSystemFeeds:
    system_id: str
    feeds: tuple[HeatpumpFeedInfo, ...]

    @property
    def target_feed(self) -> HeatpumpFeedInfo | None:
        return next((f for f in self.feeds if f.name == TARGET_FEED), None)

    @property
    def has_target_feed(self) -> bool:
        return self.target_feed is not None

    @property
    def requested_feeds(self) -> tuple[str, ...]:
        available = {f.name for f in self.feeds}
        return tuple(name for name in REQUESTED_FEEDS if name in available)


@dataclass(frozen=True)
class HeatpumpBatch:
    observations: tuple[Observation, ...]
    covariates: tuple[Covariate, ...]


def _decode_json(raw: str | bytes) -> object:
    return json.loads(raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw)


def _finite_number(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _non_neg_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _validate_chunk_days(chunk_days: int) -> int:
    if isinstance(chunk_days, bool) or not isinstance(chunk_days, int) or chunk_days <= 0:
        raise ValueError(f"chunk_days must be a positive int, got {chunk_days!r}")
    return chunk_days


def chunk_utc_range(start_utc: int, end_utc: int, *, chunk_days: int = DEFAULT_CHUNK_DAYS) -> tuple[tuple[int, int], ...]:
    days = _validate_chunk_days(chunk_days)
    start, end = align_5m_floor(start_utc), align_5m_ceil(end_utc)
    if start > end:
        raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
    step = days * 86400
    return tuple((cur, min(cur + step, end)) for cur in range(start, end, step))


def _catalog_entry_to_entity(item: object) -> Entity | None:
    if not isinstance(item, Mapping):
        return None
    sys_id = _non_neg_int(item.get("id"))
    if sys_id is None or sys_id == 0:
        return None
    location = str(item.get("location") or "").strip()
    meta = tuple(
        (key, str(item[key]).strip())
        for key in _CATALOG_META_KEYS
        if item.get(key) is not None and str(item[key]).strip() != ""
    )
    return Entity(
        HEATPUMP_SOURCE_ID, str(sys_id), location or f"System {sys_id}",
        metadata=meta,
    )


def parse_catalog(raw_json: str | bytes) -> tuple[Entity, ...]:
    payload = _decode_json(raw_json)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list for catalog, got {type(payload).__name__}")
    return tuple(e for e in (_catalog_entry_to_entity(item) for item in payload) if e is not None)


def parse_available_feeds(system_id: str, raw_json: str | bytes) -> HeatpumpSystemFeeds | None:
    payload = _decode_json(raw_json)
    if not isinstance(payload, Mapping) or payload.get("success") is False:
        return None
    raw_feeds = payload.get("feeds")
    if not isinstance(raw_feeds, Mapping) or not raw_feeds:
        return None
    parsed: list[HeatpumpFeedInfo] = []
    for name, info in raw_feeds.items():
        if not isinstance(info, Mapping):
            continue
        start, end = _non_neg_int(info.get("start_time")), _non_neg_int(info.get("end_time"))
        if start is None or end is None or start > end:
            continue
        unit = str(info["unit"]).strip() if info.get("unit") is not None else None
        parsed.append(HeatpumpFeedInfo(str(name), start, end, _finite_number(info.get("interval")), unit))
    return HeatpumpSystemFeeds(str(system_id).strip(), tuple(parsed)) if parsed else None


def _index_feed_series(raw_series: object, start: int, end: int) -> dict[int, float]:
    if not isinstance(raw_series, list):
        return {}
    indexed: dict[int, float] = {}
    for pair in raw_series:
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        ts, val = _non_neg_int(pair[0]), _finite_number(pair[1])
        if ts is not None and val is not None and start <= ts < end and ts % INTERVAL_SECONDS == 0:
            indexed[ts] = val
    return indexed


def parse_timeseries(
    system_id: str,
    raw_json: str | bytes,
    *,
    start_utc: int,
    end_utc: int,
    quality: Quality = Quality.RECONCILED,
) -> HeatpumpBatch:
    start, end = validate_5m_timestamp(start_utc), validate_5m_timestamp(end_utc)
    sid = str(system_id).strip()
    payload = _decode_json(raw_json)
    if not isinstance(payload, Mapping) or payload.get("success") is False:
        return HeatpumpBatch((), ())
    series = {name: _index_feed_series(payload.get(name), start, end) for name in REQUESTED_FEEDS}
    obs: list[Observation] = []
    covs: list[Covariate] = []
    for ts in utc_grid_5m(start, end):
        elec = series[TARGET_FEED].get(ts)
        load_kw = None if elec is None else w_to_kw(elec)
        if load_kw is not None and not HEATPUMP_HYGIENE.is_valid_load(load_kw, entity_id=sid, timestamp_utc=ts):
            load_kw = None
        obs.append(Observation(ts, HEATPUMP_SOURCE_ID, sid, load_kw, load_kw is None, quality))
        for feed_name, cov_name, convert_w in _COV_FEED_MAP:
            val = series[feed_name].get(ts)
            if val is not None:
                covs.append(Covariate(ts, HEATPUMP_SOURCE_ID, sid, cov_name, w_to_kw(val) if convert_w else val, quality))
    return HeatpumpBatch(tuple(obs), tuple(covs))


class HeatpumpClient:

    def __init__(
        self,
        http: HttpClient,
        *,
        base_url: str = DEFAULT_BASE_URL,
        chunk_days: int = DEFAULT_CHUNK_DAYS,
        timeout_s: float = 30.0,
    ) -> None:
        self._http, self._base_url = http, base_url.rstrip("/")
        self._chunk_days = _validate_chunk_days(chunk_days)
        self._timeout_s = timeout_s

    def fetch_catalog(self) -> tuple[Entity, ...]:
        return parse_catalog(self._http.get(f"{self._base_url}/system/list/public.json", timeout_s=self._timeout_s))

    def fetch_available_feeds(self, system_id: str) -> HeatpumpSystemFeeds | None:
        url = f"{self._base_url}/timeseries/available?{urlencode({'id': str(system_id).strip()})}"
        return parse_available_feeds(str(system_id), self._http.get(url, timeout_s=self._timeout_s))

    def fetch_timeseries(
        self,
        system_id: str,
        start_utc: int,
        end_utc: int,
        *,
        feeds: Sequence[str] = REQUESTED_FEEDS,
        quality: Quality = Quality.RECONCILED,
    ) -> HeatpumpBatch:
        if not feeds:
            return HeatpumpBatch((), ())
        obs: list[Observation] = []
        covs: list[Covariate] = []
        feed_param = ",".join(feeds)
        for chunk_start, chunk_end in chunk_utc_range(start_utc, end_utc, chunk_days=self._chunk_days):
            query = urlencode({
                "id": str(system_id).strip(), "feeds": feed_param,
                "start": chunk_start, "end": chunk_end,
                "interval": INTERVAL_SECONDS, "average": 1, "timeformat": "unix",
            })
            raw = self._http.get(f"{self._base_url}/timeseries/data?{query}", timeout_s=self._timeout_s)
            part = parse_timeseries(str(system_id), raw, start_utc=chunk_start, end_utc=chunk_end, quality=quality)
            obs.extend(part.observations)
            covs.extend(part.covariates)
        return HeatpumpBatch(tuple(obs), tuple(covs))


def _date_range_to_utc(start_date: date, end_date: date) -> tuple[int, int]:
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    start_utc = to_epoch_utc(datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc))
    next_day = end_date + timedelta(days=1)
    end_utc = to_epoch_utc(datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc))
    return start_utc, end_utc


def _filter_active_entities(
    catalog: Sequence[Entity], now_utc: int, active_within_days: int, entity_ids: Sequence[str] | None
) -> list[Entity]:
    cutoff = now_utc - active_within_days * 86400
    wanted = set(entity_ids) if entity_ids is not None else None
    return [
        e for e in catalog
        if (wanted is not None and e.entity_id in wanted)
        or (wanted is None and (e.last_seen_utc is None or e.last_seen_utc >= cutoff))
    ]


class HeatpumpSource(DataSource):

    def __init__(self, client: HeatpumpClient, *, reconcile_workers: int = HEATPUMP_RECONCILE_WORKERS) -> None:
        self._client = client
        self._reconcile_workers = require_pos_int(reconcile_workers, "reconcile_workers")

    @property
    def spec(self) -> SourceSpec:
        return HEATPUMP_SPEC

    def fetch_catalog(self) -> CatalogBatch:
        return CatalogBatch(self._client.fetch_catalog())

    def _safe_available(self, sid: str) -> tuple[str, HeatpumpSystemFeeds | None, Exception | None]:
        try:
            return sid, self._client.fetch_available_feeds(sid), None
        except requests.RequestException as exc:
            return sid, None, exc

    def _safe_fetch_entity(
        self, task: tuple[Entity, int, int, Quality]
    ) -> tuple[Entity, HeatpumpBatch | None, Exception | None]:
        ent, start_utc, end_utc, quality = task
        try:
            batch = self._client.fetch_timeseries(
                ent.entity_id, start_utc, end_utc, feeds=REQUESTED_FEEDS, quality=quality,
            )
            return ent, batch, None
        except requests.RequestException as exc:
            return ent, None, exc

    def _collect_entity_batches(
        self, entities: Sequence[Entity], start_utc: int, end_utc: int, *, quality: Quality, workers: int
    ) -> tuple[tuple[Observation, ...], tuple[Covariate, ...], tuple[Entity, ...], int, int]:
        obs: list[Observation] = []
        covs: list[Covariate] = []
        updated: list[Entity] = []
        ok = failed = 0
        tasks = [(e, start_utc, end_utc, quality) for e in entities]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ent, batch, err in pool.map(self._safe_fetch_entity, tasks):
                if err is not None or batch is None:
                    failed += 1
                    continue
                obs.extend(batch.observations)
                covs.extend(batch.covariates)
                seen = [o.timestamp_utc for o in batch.observations if not o.is_missing]
                if seen:
                    updated.append(Entity(ent.source, ent.entity_id, ent.name, ent.metadata, ent.first_seen_utc, max(seen)))
                ok += 1
        return tuple(obs), tuple(covs), tuple(updated), ok, failed

    def plan_backfill(
        self,
        start_date: date,
        end_date: date,
        *,
        entity_ids: Sequence[str] | None = None,
        workers: int = 2,
        known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers!r}")
        start_utc, end_utc = _date_range_to_utc(start_date, end_date)
        catalog = tuple(known_entities) if known_entities else self._client.fetch_catalog()
        wanted = set(entity_ids) if entity_ids is not None else None
        entities = [e for e in catalog if wanted is None or e.entity_id in wanted]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            avail_results = list(pool.map(self._safe_available, [e.entity_id for e in entities]))
        return self._build_backfill_plan(entities, avail_results, start_utc, end_utc)

    def _build_backfill_plan(
        self,
        entities: Sequence[Entity],
        avail_results: Sequence[tuple[str, HeatpumpSystemFeeds | None, Exception | None]],
        start_utc: int,
        end_utc: int,
    ) -> BackfillPlan:
        by_id = {e.entity_id: e for e in entities}
        units: list[BackfillUnit] = []
        updated_entities: list[Entity] = []
        failed = 0
        for sid, feeds, err in avail_results:
            if err is not None:
                failed += 1
                continue
            if feeds is None or feeds.target_feed is None:
                continue
            tf, ent = feeds.target_feed, by_id[sid]
            updated_entities.append(Entity(ent.source, sid, ent.name, ent.metadata, tf.start_utc, tf.end_utc))
            eff_start = max(start_utc, align_5m_floor(tf.start_utc))
            eff_end = min(end_utc, align_5m_ceil(tf.end_utc))
            if eff_start >= eff_end:
                continue
            for c_start, c_end in chunk_utc_range(eff_start, eff_end):
                units.append(BackfillUnit(f"{sid}:{c_start}:{c_end}", (sid, feeds.requested_feeds, c_start, c_end)))
        units.sort(key=lambda u: (u.payload[2], int(u.payload[0]) if str(u.payload[0]).isdigit() else str(u.payload[0])))  # type: ignore[index]
        return BackfillPlan("backfill_chunk", tuple(units), tuple(updated_entities), failed)

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        assert isinstance(unit.payload, tuple)
        sid, feeds, c_start, c_end = unit.payload
        batch = self._client.fetch_timeseries(sid, c_start, c_end, feeds=feeds, quality=Quality.RECONCILED)
        return SourceBatch(batch.observations, batch.covariates)

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        if ctx.workers < 1:
            raise ValueError(f"workers must be >= 1, got {ctx.workers!r}")
        end_utc = align_5m_floor(ctx.now_utc)
        start_utc = max(0, end_utc - ctx.lookback_minutes * 60)
        catalog = ctx.known_entities if ctx.known_entities else self._client.fetch_catalog()
        active = _filter_active_entities(catalog, ctx.now_utc, ctx.active_within_days, ctx.entity_ids)
        base_entities = tuple(catalog) if not ctx.known_entities else ()
        obs, covs, updated, ok, failed = self._collect_entity_batches(
            active, start_utc, end_utc, quality=Quality.LIVE, workers=ctx.workers,
        )
        policy = HEATPUMP_HYGIENE.poll_failure_policy
        if policy is not None and policy.exceeds_threshold(len(active), failed):
            return PollBatch(SourceBatch((), (), base_entities), succeeded_items=ok, failed_items=failed)
        return PollBatch(SourceBatch(obs, covs, base_entities + updated), succeeded_items=ok, failed_items=failed)

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        if days_back <= 0:
            return ()
        today_utc = now_utc.astimezone(timezone.utc).date()
        units: list[ReconcileUnit] = []
        for offset in range(days_back, 0, -1):
            day = today_utc - timedelta(days=offset)
            day_start, day_end = _date_range_to_utc(day, day)
            units.append(ReconcileUnit(day.isoformat(), day, day_start, day_end, backfill_scope="reconcile_day"))
        return tuple(units)

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        catalog = self._client.fetch_catalog()
        if not catalog:
            return None
        obs, covs, updated, _ok, failed = self._collect_entity_batches(
            catalog, unit.start_utc, unit.end_utc, quality=Quality.RECONCILED, workers=self._reconcile_workers,
        )
        policy = HEATPUMP_HYGIENE.reconcile_failure_policy
        if policy is not None and policy.exceeds_threshold(len(catalog), failed):
            raise requests.RequestException(
                f"Heatpump reconcile failed for {failed}/{len(catalog)} systems on {unit.trading_date}"
            )
        return SourceBatch(obs, covs, updated)
