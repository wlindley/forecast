"""Shared NZ EMI RTD aggregation, hierarchy types, canonical batch, and parsing helpers.

User docs:
    Import `NZ_SOURCE_ID`, `NZ_TZ`, `Island`, `ReconciliationType`,
    `NzHierarchyRow`, `NzDispatchBatch`, `NzRtdAccumulator`, `decode_utf8_text`,
    and `parse_optional_float` when building or consuming NZ EMI historical
    and live RTD parsers. Both `nz_emi_hist` and `nz_emi_live` return
    `NzDispatchBatch` carrying uniform `Observation` and tall `Covariate` rows.

Maintainer docs:
    Leaf helper inside `forecast_data.sources` depending only on stdlib and
    `forecast_data.models` (no HTTP dependency). Multi-unit POC summing stays
    in `NzRtdAccumulator` so historical (`Quality.RECONCILED`) and live
    (`Quality.LIVE`) parsers emit identical per-`(ts, poc)` totals and sparse
    boolean flags (`is_dead=1.0`, `is_disconnected=1.0` when true).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from zoneinfo import ZoneInfo

from forecast_data.models import (
    Covariate, Observation, Quality, mw_to_kw, validate_5m_timestamp,
)

NZ_SOURCE_ID = "nz_emi"
NZ_TZ = ZoneInfo("Pacific/Auckland")


class ReconciliationType(str, Enum):
    """NZ EMI NSP classification: grid (GN/GD/GG) vs embedded (EN/NP)."""
    GN = "GN"
    GD = "GD"
    GG = "GG"
    EN = "EN"
    NP = "NP"


class Island(str, Enum):
    """NZ EMI island classification (`NI`, `SI`, or `Unknown` when omitted on new NSPs)."""
    NI = "NI"
    SI = "SI"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class NzHierarchyRow:
    """Effective-dated NZ EMI Network Supply Point hierarchy mapping."""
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
        # Embedded networks (EN/NP) are already metered inside their parent GXP;
        # excluding them from parent rollups prevents double-counting.
        return not self.is_embedded

    def is_active_on(self, day: date) -> bool:
        return self.start_date <= day and (self.end_date is None or day <= self.end_date)


@dataclass(frozen=True)
class NzDispatchBatch:
    """Canonical NZ EMI observations and tall covariates from historical or live RTD."""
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
    """Decode UTF-8 bytes or str while stripping any leading BOM."""
    return raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw.lstrip("\ufeff")


def parse_optional_float(value: object) -> float | None:
    """Parse an optional numeric value from CSV text or JSON primitives."""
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
    """Sum multi-unit NZ EMI RTD rows per `(timestamp_utc, poc)` into canonical records."""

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
        """Accumulate one RTD unit row, converting MW->kW and summing per `(ts, poc)`."""
        ts = validate_5m_timestamp(timestamp_utc)
        poc_code = poc.strip()
        self._pocs.add(poc_code)
        acc = self._buckets.setdefault((ts, poc_code), _PocIntervalAccum())
        # Multi-unit POCs (e.g. ARI1102) split load and generation across unit rows; sum instead of overwriting.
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
        """Materialize sorted observations/covariates, optionally filling skipped slots as missing."""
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
