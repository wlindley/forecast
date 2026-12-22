from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Final
from zoneinfo import ZoneInfo

from forecast_data.models import (
    INTERVAL_SECONDS,
    Observation,
    Quality,
    mw_to_kw,
    utc_grid_5m,
)

NYISO_SOURCE_ID: Final[str] = "nyiso"
NYISO_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
NYISO_EARLIEST_DATE: Final[date] = date(2001, 5, 26)
NYISO_TOTAL_KEY: Final[str] = "NYCA"
_TZ_OFFSETS: Final[dict[str, timezone]] = {
    "EST": timezone(timedelta(hours=-5)),
    "EDT": timezone(timedelta(hours=-4)),
}
_REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("Time Stamp", "Time Zone", "Name", "PTID", "Load")


@dataclass(frozen=True, slots=True)
class NyisoZone:
    name: str
    ptid: str
    display_name: str


NYISO_ZONES: Final[tuple[NyisoZone, ...]] = (
    NyisoZone("CAPITL", "61757", "Capital (Zone F)"),
    NyisoZone("CENTRL", "61754", "Central (Zone C)"),
    NyisoZone("DUNWOD", "61760", "Dunwoodie (Zone I)"),
    NyisoZone("GENESE", "61753", "Genesee (Zone B)"),
    NyisoZone("HUD VL", "61758", "Hudson Valley (Zone G)"),
    NyisoZone("LONGIL", "61762", "Long Island (Zone K)"),
    NyisoZone("MHK VL", "61756", "Mohawk Valley (Zone E)"),
    NyisoZone("MILLWD", "61759", "Millwood (Zone H)"),
    NyisoZone("N.Y.C.", "61761", "New York City (Zone J)"),
    NyisoZone("NORTH", "61755", "North (Zone D)"),
    NyisoZone("WEST", "61752", "West (Zone A)"),
)
NYISO_ZONES_BY_NAME: Final[dict[str, NyisoZone]] = {z.name: z for z in NYISO_ZONES}


@dataclass(frozen=True)
class NyisoBatch:
    observations: tuple[Observation, ...]


def nyiso_trading_day_grid_utc(trading_date: date) -> tuple[int, ...]:
    start_dt = datetime(trading_date.year, trading_date.month, trading_date.day, 0, 0, tzinfo=NYISO_TZ)
    next_day = trading_date + timedelta(days=1)
    end_dt = datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=NYISO_TZ)
    return utc_grid_5m(
        int(start_dt.astimezone(timezone.utc).timestamp()),
        int(end_dt.astimezone(timezone.utc).timestamp()),
    )


def parse_nyiso_timestamp_utc(raw_timestamp: str, raw_tz: str) -> int:
    tz_key = raw_tz.strip().upper()
    tz = _TZ_OFFSETS.get(tz_key)
    if tz is None:
        raise ValueError(f"Unsupported NYISO Time Zone token: {raw_tz!r}")
    naive = datetime.strptime(raw_timestamp.strip(), "%m/%d/%Y %H:%M:%S")
    aware = naive.replace(tzinfo=tz)
    epoch = int(aware.astimezone(timezone.utc).timestamp())
    actual_offset = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(NYISO_TZ).utcoffset()
    if actual_offset != aware.utcoffset():
        raise ValueError(f"Mismatched NYISO timezone {raw_tz!r} for timestamp {raw_timestamp!r}")
    return epoch


def _parse_load_kw(raw_load: str | None) -> float | None:
    text = (raw_load or "").strip()
    return None if not text else mw_to_kw(float(text))


def _collect_pal_values(
    reader: csv.DictReader[str],
    *,
    grid_set: frozenset[int],
    allowed_set: frozenset[str],
    start_utc: int | None,
    end_utc: int | None,
) -> dict[tuple[int, str], float | None]:
    values: dict[tuple[int, str], float | None] = {}
    for row in reader:
        zone_name = (row.get("Name") or "").strip()
        if zone_name not in allowed_set:
            continue
        ts_utc = parse_nyiso_timestamp_utc(row["Time Stamp"], row["Time Zone"])
        if ts_utc % INTERVAL_SECONDS != 0 or ts_utc not in grid_set:
            continue
        if start_utc is not None and ts_utc < start_utc:
            continue
        if end_utc is not None and ts_utc >= end_utc:
            continue
        val = _parse_load_kw(row.get("Load"))
        key = (ts_utc, zone_name)
        if key not in values or val is not None:
            values[key] = val
    return values


def _build_observations(
    values: dict[tuple[int, str], float | None],
    *,
    grid: tuple[int, ...],
    allowed_zones: tuple[str, ...],
    quality: Quality,
    start_utc: int | None,
    end_utc: int | None,
    fill_missing_grid: bool,
) -> tuple[Observation, ...]:
    if fill_missing_grid:
        if not values:
            raise ValueError("NYISO PAL CSV contained no valid in-grid observations")
        filtered_grid = (
            ts for ts in grid
            if (start_utc is None or ts >= start_utc) and (end_utc is None or ts < end_utc)
        )
        return tuple(
            Observation(ts, NYISO_SOURCE_ID, zone, values.get((ts, zone)), values.get((ts, zone)) is None, quality)
            for ts in filtered_grid
            for zone in allowed_zones
        )
    return tuple(
        Observation(ts, NYISO_SOURCE_ID, zone, values[(ts, zone)], values[(ts, zone)] is None, quality)
        for ts, zone in sorted(values)
    )


def _open_pal_reader(raw_text: str) -> csv.DictReader[str]:
    reader = csv.DictReader(io.StringIO(raw_text))
    fieldnames = tuple(reader.fieldnames or ())
    missing = [col for col in _REQUIRED_COLUMNS if col not in fieldnames]
    if missing:
        raise ValueError(f"NYISO PAL CSV missing required columns: {missing}")
    return reader


def parse_pal_csv(
    raw_text: str,
    *,
    trading_date: date,
    quality: Quality,
    include_entities: frozenset[str] | None = None,
    start_utc: int | None = None,
    end_utc: int | None = None,
    fill_missing_grid: bool = True,
) -> NyisoBatch:
    reader = _open_pal_reader(raw_text)
    grid = nyiso_trading_day_grid_utc(trading_date)
    allowed_zones = tuple(z.name for z in NYISO_ZONES if include_entities is None or z.name in include_entities)
    values = _collect_pal_values(
        reader, grid_set=frozenset(grid), allowed_set=frozenset(allowed_zones),
        start_utc=start_utc, end_utc=end_utc,
    )
    obs = _build_observations(
        values, grid=grid, allowed_zones=allowed_zones, quality=quality,
        start_utc=start_utc, end_utc=end_utc, fill_missing_grid=fill_missing_grid,
    )
    return NyisoBatch(obs)
