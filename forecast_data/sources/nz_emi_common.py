"""Shared NZ EMI RTD aggregation, canonical batch type, and parsing helpers.

User docs:
    Import `NZ_TZ`, `NzDispatchBatch`, `NzRtdAccumulator`, `decode_utf8_text`,
    and `parse_optional_float` when building or consuming NZ EMI historical
    and live RTD parsers. Both `nz_emi_hist` and `nz_emi_live` return
    `NzDispatchBatch`.

Maintainer docs:
    Leaf helper inside `forecast_data.sources` depending only on stdlib and
    `forecast_data.models` (no HTTP dependency). Keeping multi-unit POC summing
    in one accumulator guarantees historical reconciliation (`Quality.RECONCILED`)
    and live polling (`Quality.LIVE`) compute identical per-`(ts, poc)` totals.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from zoneinfo import ZoneInfo

from forecast_data.models import (
    NzCovariate, Observation, Quality, Source, mw_to_kw, validate_5m_timestamp,
)

NZ_TZ = ZoneInfo("Pacific/Auckland")


@dataclass(frozen=True)
class NzDispatchBatch:
    """Canonical NZ EMI observations and covariates from historical or live RTD."""
    observations: tuple[Observation, ...]
    covariates: tuple[NzCovariate, ...]
    trading_date: date | None = None


@dataclass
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
        covs: list[NzCovariate] = []
        for (ts, poc), acc in self._buckets.items():
            obs.append(Observation(ts, Source.NZ_EMI, poc, acc.load_kw, acc.load_kw is None, quality))
            covs.append(NzCovariate(ts, poc, acc.gen_kw, acc.price, acc.is_dead, acc.is_disconnected, quality))
        if self._pocs:
            for ts in expected_timestamps:
                for poc in self._pocs:
                    if (ts, poc) not in self._buckets:
                        obs.append(Observation(ts, Source.NZ_EMI, poc, None, True, quality))
        obs.sort(key=lambda o: (o.timestamp_utc, o.entity_id))
        covs.sort(key=lambda c: (c.timestamp_utc, c.entity_id))
        return NzDispatchBatch(tuple(obs), tuple(covs), trading_date=trading_date)
