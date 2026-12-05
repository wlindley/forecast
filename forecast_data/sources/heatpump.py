"""HeatpumpMonitor.org (OpenEnergyMonitor / Emoncms) catalog and timeseries client.

User docs:
    Use `HeatpumpClient(http)` to list public systems (`fetch_catalog`),
    discover per-system feeds (`fetch_available_feeds`), and fetch 5-minute
    UTC-aligned load and covariate timeseries (`fetch_timeseries`) in 30-day
    chunks. Pure helpers (`chunk_utc_range`, `parse_catalog`,
    `parse_available_feeds`, `parse_timeseries`) run without HTTP I/O.

Maintainer docs:
    Depends only on `forecast_data.models` and `forecast_data.boundaries.http`.
    Emoncms anchors `/timeseries/data?interval=300&average=1` buckets to `start`
    and treats `end` inclusively, so requests align `[start, end)` to 300s
    multiples and `parse_timeseries` filters strictly to `start <= ts < end`.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlencode

from forecast_data.boundaries.http import HttpClient

from forecast_data.models import (
    INTERVAL_SECONDS, Entity, HeatpumpCovariate, Observation, Quality, Source,
    align_5m_ceil, align_5m_floor, utc_grid_5m, validate_5m_timestamp, w_to_kw,
)

DEFAULT_BASE_URL = "https://heatpumpmonitor.org"
DEFAULT_CHUNK_DAYS = 30
TARGET_FEED = "heatpump_elec"
COVARIATE_FEEDS = ("immersion_elec", "heatpump_heat", "heatpump_outsideT", "heatpump_roomT")
REQUESTED_FEEDS = (TARGET_FEED, *COVARIATE_FEEDS)
_CATALOG_META_KEYS = (
    "location", "hp_manufacturer", "hp_model", "hp_type", "hp_output",
    "floor_area", "heat_loss", "property", "electricity_tariff",
    "latitude", "longitude", "solar_pv_generation", "battery_storage_capacity",
)


@dataclass(frozen=True)
class HeatpumpFeedInfo:
    """Metadata for one available feed on a HeatpumpMonitor system."""
    name: str
    start_utc: int
    end_utc: int
    interval_s: float | None = None
    unit: str | None = None


@dataclass(frozen=True)
class HeatpumpSystemFeeds:
    """Validated available feeds discovered via `/timeseries/available`."""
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
    """Canonical 5-minute UTC observations and covariates for one system."""
    observations: tuple[Observation, ...]
    covariates: tuple[HeatpumpCovariate, ...]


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
    """Align `[start_utc, end_utc)` to 300s and split into non-overlapping chunks."""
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
        Source.HEATPUMP, str(sys_id), location or f"System {sys_id}",
        metadata=meta, last_seen_utc=_non_neg_int(item.get("last_updated")),
    )


def parse_catalog(raw_json: str | bytes) -> tuple[Entity, ...]:
    """Parse `/system/list/public.json` into canonical `Entity` rows."""
    payload = _decode_json(raw_json)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list for catalog, got {type(payload).__name__}")
    return tuple(e for e in (_catalog_entry_to_entity(item) for item in payload) if e is not None)


def parse_available_feeds(system_id: str, raw_json: str | bytes) -> HeatpumpSystemFeeds | None:
    """Parse `/timeseries/available` JSON; return `None` for invalid/unmapped systems."""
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
        # Half-open [start, end) drops Emoncms's inclusive end bucket to avoid chunk overlap.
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
    """Parse `/timeseries/data` JSON onto the half-open 5m UTC grid `[start, end)`."""
    start, end = validate_5m_timestamp(start_utc), validate_5m_timestamp(end_utc)
    sid = str(system_id).strip()
    payload = _decode_json(raw_json)
    if not isinstance(payload, Mapping) or payload.get("success") is False:
        return HeatpumpBatch((), ())
    series = {name: _index_feed_series(payload.get(name), start, end) for name in REQUESTED_FEEDS}
    obs: list[Observation] = []
    covs: list[HeatpumpCovariate] = []
    for ts in utc_grid_5m(start, end):
        elec = series[TARGET_FEED].get(ts)
        obs.append(Observation(ts, Source.HEATPUMP, sid, None if elec is None else w_to_kw(elec), elec is None, quality))
        imm, heat = series["immersion_elec"].get(ts), series["heatpump_heat"].get(ts)
        out_t, room_t = series["heatpump_outsideT"].get(ts), series["heatpump_roomT"].get(ts)
        if any(v is not None for v in (imm, heat, out_t, room_t)):
            covs.append(HeatpumpCovariate(
                ts, sid, None if imm is None else w_to_kw(imm), None if heat is None else w_to_kw(heat),
                out_t, room_t, quality,
            ))
    return HeatpumpBatch(tuple(obs), tuple(covs))


class HeatpumpClient:
    """Unauthenticated HTTP client for HeatpumpMonitor.org public endpoints."""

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
        """Fetch aligned 5m timeseries in `chunk_days` windows across `[start, end)`."""
        if not feeds:
            return HeatpumpBatch((), ())
        obs: list[Observation] = []
        covs: list[HeatpumpCovariate] = []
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
