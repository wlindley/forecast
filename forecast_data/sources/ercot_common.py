from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from forecast_data.models import (
    Observation, Quality, align_5m_floor, mw_to_kw, to_epoch_utc, utc_grid_5m,
)
from forecast_data.sources.base import SourceAuthError, SourceNotConfiguredError

ERCOT_SOURCE_ID = "ercot"
ERCOT_TZ = ZoneInfo("America/Chicago")
EARLIEST_ERCOT_DATE = date(2025, 5, 29)
ERCOT_DEMAND_ENTITY_ID = "ERCOT_DEMAND"
ERCOT_ESR_ENTITY_ID = "ERCOT_ESR_CHARGING"
ERCOT_ALL_ENTITY_IDS = (ERCOT_DEMAND_ENTITY_ID, ERCOT_ESR_ENTITY_ID)
ERCOT_ENV_VARS = (
    "ERCOT_API_USERNAME",
    "ERCOT_API_PASSWORD",
    "ERCOT_ESR_API_SUBSCRIPTION_KEY",
)


class ErcotAuthError(SourceAuthError):
    pass


class ErcotNotConfiguredError(ErcotAuthError, SourceNotConfiguredError):
    pass


@dataclass(frozen=True)
class ErcotCredentials:
    username: str
    password: str
    subscription_key: str

    def __post_init__(self) -> None:
        for field_name in ("username", "password", "subscription_key"):
            raw = getattr(self, field_name)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            object.__setattr__(self, field_name, raw.strip())

    def __repr__(self) -> str:
        return "ErcotCredentials(username=<redacted>, password=<redacted>, subscription_key=<redacted>)"


@dataclass(frozen=True)
class ErcotBatch:
    observations: tuple[Observation, ...]
    sample_count: int = 0


def ercot_trading_day_grid_utc(trading_date: date) -> tuple[int, ...]:
    next_day = trading_date + timedelta(days=1)
    start_ct = datetime(trading_date.year, trading_date.month, trading_date.day, tzinfo=ERCOT_TZ)
    end_ct = datetime(next_day.year, next_day.month, next_day.day, tzinfo=ERCOT_TZ)
    return utc_grid_5m(to_epoch_utc(start_ct), to_epoch_utc(end_ct))


def ercot_local_query_window(start_utc: int, end_utc: int) -> tuple[str, str]:
    if start_utc > end_utc:
        raise ValueError(f"start_utc ({start_utc}) must be <= end_utc ({end_utc})")
    s_loc = datetime.fromtimestamp(start_utc, tz=timezone.utc).astimezone(ERCOT_TZ)
    e_loc = datetime.fromtimestamp(max(start_utc, end_utc - 1), tz=timezone.utc).astimezone(ERCOT_TZ)
    s_naive, e_naive = s_loc.replace(tzinfo=None), e_loc.replace(tzinfo=None)
    if s_loc.utcoffset() != e_loc.utcoffset():
        lo, hi = min(s_naive, e_naive) - timedelta(hours=1), max(s_naive, e_naive) + timedelta(hours=1)
    else:
        lo, hi = s_naive, e_naive
    return lo.strftime("%Y-%m-%dT%H:%M:%S"), hi.strftime("%Y-%m-%dT%H:%M:%S")


def parse_dst_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    token = str(value).strip().upper()
    if token in ("Y", "TRUE", "1"):
        return True
    if token in ("N", "FALSE", "0", ""):
        return False
    raise ValueError(f"Invalid ERCOT DSTFlag value: {value!r}")


def _parse_iso_dt(raw: str) -> datetime:
    text = raw.strip()
    return datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text)


def _parse_utc_epoch(raw_utc: object) -> float | None:
    if raw_utc is None:
        return None
    text = str(raw_utc).strip()
    if not text:
        return None
    dt = _parse_iso_dt(text)
    if dt.tzinfo is None or dt.utcoffset() is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def resolve_ercot_timestamp_utc(local_ts: str, dst_flag: object, raw_utc: object = None) -> tuple[float, bool]:
    dt = _parse_iso_dt(local_ts)
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return dt.timestamp(), True
    fold = 1 if parse_dst_flag(dst_flag) else 0
    expected = dt.replace(tzinfo=ERCOT_TZ, fold=fold).astimezone(timezone.utc).timestamp()
    actual = _parse_utc_epoch(raw_utc)
    consistent = True if actual is None else abs(actual - expected) < 1.0
    return expected, consistent


def _parse_finite_optional(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got bool {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        parsed = float(text)
    elif isinstance(value, (int, float)):
        parsed = float(value)
    else:
        raise ValueError(f"Expected numeric value, got {type(value).__name__}")
    return parsed if math.isfinite(parsed) else None


def _resolve_columns(payload: Mapping[str, object]) -> dict[str, int]:
    fields = payload.get("fields")
    if not isinstance(fields, list):
        raise ValueError("ERCOT response missing 'fields' list")
    col_map: dict[str, int] = {}
    for idx, field in enumerate(fields):
        if isinstance(field, Mapping) and isinstance(field.get("name"), str):
            col_map[str(field["name"]).strip().lower()] = idx
    for required in ("agcexectime", "systemdemand", "esrchargingmw"):
        if required not in col_map:
            raise ValueError(f"ERCOT response missing required field {required!r}")
    return col_map


def _cell(row: list[object], idx: int | None) -> object:
    return row[idx] if (idx is not None and 0 <= idx < len(row)) else None


def _bucket_means(
    samples: Mapping[float, tuple[bool, float | None, float | None]],
) -> dict[tuple[int, str], float]:
    sums: dict[tuple[int, str], list[float]] = {}
    for ts_utc, (_ok, demand_mw, esr_mw) in samples.items():
        slot = align_5m_floor(int(ts_utc))
        for eid, val in ((ERCOT_DEMAND_ENTITY_ID, demand_mw), (ERCOT_ESR_ENTITY_ID, esr_mw)):
            if val is not None:
                sums.setdefault((slot, eid), [0.0, 0.0])
                sums[(slot, eid)][0] += val
                sums[(slot, eid)][1] += 1.0
    return {k: mw_to_kw(total / count) for k, (total, count) in sums.items()}


class ErcotIntervalAccumulator:

    def __init__(self) -> None:
        self._samples: dict[float, tuple[bool, float | None, float | None]] = {}

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def _add_row(
        self, row: list[object], cols: Mapping[str, int], start_utc: int | None, end_utc: int | None
    ) -> bool:
        raw_local = _cell(row, cols["agcexectime"])
        if raw_local is None:
            return False
        ts_utc, consistent = resolve_ercot_timestamp_utc(
            str(raw_local), _cell(row, cols.get("dstflag")), _cell(row, cols.get("agcexectimeutc"))
        )
        if (start_utc is not None and ts_utc < start_utc) or (end_utc is not None and ts_utc >= end_utc):
            return False
        prev = self._samples.get(ts_utc)
        if prev is not None and prev[0] and not consistent:
            return False
        demand = _parse_finite_optional(_cell(row, cols["systemdemand"]))
        esr = _parse_finite_optional(_cell(row, cols["esrchargingmw"]))
        self._samples[ts_utc] = (consistent, demand, esr)
        return True

    def add_page(
        self, payload: Mapping[str, object], *, start_utc: int | None = None, end_utc: int | None = None
    ) -> int:
        data = payload.get("data")
        if data is None:
            return 0
        if not isinstance(data, list):
            raise ValueError("ERCOT response 'data' must be a list")
        if not data:
            return 0
        cols = _resolve_columns(payload)
        return sum(1 for row in data if isinstance(row, list) and self._add_row(row, cols, start_utc, end_utc))

    def build(
        self,
        quality: Quality,
        *,
        expected_timestamps: Iterable[int] = (),
        include_entities: frozenset[str] | None = None,
    ) -> ErcotBatch:
        if not self._samples:
            return ErcotBatch((), 0)
        means = _bucket_means(self._samples)
        entities = tuple(e for e in ERCOT_ALL_ENTITY_IDS if include_entities is None or e in include_entities)
        exp_ts = tuple(expected_timestamps)
        slots = exp_ts if exp_ts else tuple(sorted({slot for slot, _eid in means}))
        obs = [
            Observation(slot, ERCOT_SOURCE_ID, eid, means.get((slot, eid)), (slot, eid) not in means, quality)
            for slot in slots
            for eid in entities
        ]
        obs.sort(key=lambda o: (o.timestamp_utc, o.entity_id))
        return ErcotBatch(tuple(obs), len(self._samples))
