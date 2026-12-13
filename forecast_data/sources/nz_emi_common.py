from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
from zoneinfo import ZoneInfo

from forecast_data.models import (
    Covariate, Observation, Quality, mw_to_kw, to_epoch_utc, utc_grid_5m, validate_5m_timestamp,
)

NZ_SOURCE_ID = "nz_emi"
NZ_TZ = ZoneInfo("Pacific/Auckland")


def nz_trading_day_grid_utc(trading_date: date) -> tuple[int, ...]:
    next_day = trading_date + timedelta(days=1)
    start_nz = datetime(trading_date.year, trading_date.month, trading_date.day, tzinfo=NZ_TZ)
    end_nz = datetime(next_day.year, next_day.month, next_day.day, tzinfo=NZ_TZ)
    return utc_grid_5m(to_epoch_utc(start_nz), to_epoch_utc(end_nz))


class ReconciliationType(str, Enum):
    GN = "GN"
    GD = "GD"
    GG = "GG"
    EN = "EN"
    NP = "NP"


class Island(str, Enum):
    NI = "NI"
    SI = "SI"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class NzHierarchyRow:
    poc: str
    network: str
    island: Island
    region: str
    reconciliation_type: ReconciliationType
    start_date: date
    end_date: date | None = None
    embedded_under_poc: str | None = None

    def __post_init__(self) -> None:
        for field in ("poc", "network", "region"):
            val = getattr(self, field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field} must be a non-empty string, got {val!r}")
        if not isinstance(self.island, Island):
            raise ValueError(f"island must be Island, got {self.island!r}")
        if not isinstance(self.reconciliation_type, ReconciliationType):
            raise ValueError(f"reconciliation_type must be ReconciliationType, got {self.reconciliation_type!r}")
        if not isinstance(self.start_date, date) or isinstance(self.start_date, datetime):
            raise ValueError(f"start_date must be date, got {self.start_date!r}")
        if self.end_date is not None:
            if not isinstance(self.end_date, date) or isinstance(self.end_date, datetime):
                raise ValueError(f"end_date must be date or None, got {self.end_date!r}")
            if self.end_date < self.start_date:
                raise ValueError("end_date must be >= start_date")

    @property
    def is_embedded(self) -> bool:
        return (
            self.reconciliation_type in (ReconciliationType.EN, ReconciliationType.NP)
            or self.embedded_under_poc is not None
        )

    @property
    def include_in_parent_rollup(self) -> bool:
        return not self.is_embedded

    def is_active_on(self, day: date) -> bool:
        return self.start_date <= day and (self.end_date is None or day <= self.end_date)


@dataclass(frozen=True)
class NzDispatchBatch:
    observations: tuple[Observation, ...]
    covariates: tuple[Covariate, ...]
    trading_date: date | None = None


@dataclass(slots=True)
class _PocIntervalAccum:
    load_kw: float | None = None
    gen_kw: float | None = None
    price: float | None = None
    is_dead: bool = False
    is_disconnected: bool = False


def decode_utf8_text(raw: str | bytes) -> str:
    return raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw.lstrip("\ufeff")


def parse_optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got bool {value!r}")
    if isinstance(value, str):
        stripped = value.strip()
        return float(stripped) if stripped else None
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Expected numeric value, got {type(value).__name__}")


def _emit_poc_covariates(
    ts: int, poc: str, acc: _PocIntervalAccum, quality: Quality, out: list[Covariate]
) -> None:
    if acc.gen_kw is not None:
        out.append(Covariate(ts, NZ_SOURCE_ID, poc, "generation_kw", acc.gen_kw, quality))
    if acc.price is not None:
        out.append(Covariate(ts, NZ_SOURCE_ID, poc, "price_nzd_per_mwh", acc.price, quality))
    if acc.is_dead:
        out.append(Covariate(ts, NZ_SOURCE_ID, poc, "is_dead", 1.0, quality))
    if acc.is_disconnected:
        out.append(Covariate(ts, NZ_SOURCE_ID, poc, "is_disconnected", 1.0, quality))


class NzRtdAccumulator:

    def __init__(self) -> None:
        self._buckets: dict[tuple[int, str], _PocIntervalAccum] = {}
        self._pocs: set[str] = set()

    def add(
        self,
        timestamp_utc: int,
        poc: str,
        *,
        load_mw: float | None,
        gen_mw: float | None,
        price: float | None,
        is_dead: bool = False,
        is_disconnected: bool = False,
    ) -> None:
        ts = validate_5m_timestamp(timestamp_utc)
        poc_code = poc.strip()
        self._pocs.add(poc_code)
        acc = self._buckets.setdefault((ts, poc_code), _PocIntervalAccum())
        if load_mw is not None:
            acc.load_kw = (acc.load_kw or 0.0) + mw_to_kw(load_mw)
        if gen_mw is not None:
            acc.gen_kw = (acc.gen_kw or 0.0) + mw_to_kw(gen_mw)
        if acc.price is None and price is not None:
            acc.price = price
        acc.is_dead = acc.is_dead or is_dead
        acc.is_disconnected = acc.is_disconnected or is_disconnected

    def build(
        self,
        quality: Quality,
        *,
        expected_timestamps: Iterable[int] = (),
        trading_date: date | None = None,
    ) -> NzDispatchBatch:
        obs: list[Observation] = []
        covs: list[Covariate] = []
        for (ts, poc), acc in self._buckets.items():
            obs.append(Observation(ts, NZ_SOURCE_ID, poc, acc.load_kw, acc.load_kw is None, quality))
            _emit_poc_covariates(ts, poc, acc, quality, covs)
        if self._pocs:
            for ts in expected_timestamps:
                for poc in self._pocs:
                    if (ts, poc) not in self._buckets:
                        obs.append(Observation(ts, NZ_SOURCE_ID, poc, None, True, quality))
        obs.sort(key=lambda o: (o.timestamp_utc, o.entity_id))
        covs.sort(key=lambda c: (c.timestamp_utc, c.entity_id, c.name))
        return NzDispatchBatch(tuple(obs), tuple(covs), trading_date=trading_date)
