"""Canonical 5-minute UTC domain types, time helpers, and unit conversions.

User docs:
    Import `INTERVAL_SECONDS`, the enums (`Source`, `Quality`, `Island`,
    `ReconciliationType`), time helpers (`require_utc`, `to_epoch_utc`,
    `align_5m_floor`, `align_5m_ceil`, `validate_5m_timestamp`,
    `utc_grid_5m`), and power converters (`mw_to_kw`, `w_to_kw`) to build
    validated canonical observations, covariates, entities, and NZ hierarchy
    rows. All timestamps are integer UTC epoch seconds aligned to 300s
    boundaries; `utc_grid_5m(start, end)` is half-open `[start, end)`.

Maintainer docs:
    Leaf module in the `forecast_data` DAG (Python stdlib only). Invalid
    states are rejected at construction time: naive datetimes, booleans
    (which subclass `int`), non-finite floats (`NaN`/`Inf`), and unaligned
    timestamps all raise `ValueError`. Signed loads are preserved because NZ
    GXPs can report negative net injection.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum

INTERVAL_SECONDS = 300


class Source(str, Enum):
    NZ_EMI = "nz_emi"
    HEATPUMP = "heatpump"


class Quality(str, Enum):
    LIVE = "live"
    RECONCILED = "reconciled"


class ReconciliationType(str, Enum):
    """NZ EMI NSP classification: grid node (GN) vs embedded network (EN)."""
    GN = "GN"
    EN = "EN"


class Island(str, Enum):
    NI = "NI"
    SI = "SI"


def _require_non_neg_int(value: object, name: str) -> int:
    # bool subclasses int in Python; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def require_utc(dt: datetime) -> datetime:
    """Convert a timezone-aware datetime to UTC; reject naive datetimes."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Expected timezone-aware datetime, got {dt!r}")
    return dt.astimezone(timezone.utc)


def to_epoch_utc(dt: datetime) -> int:
    """Return non-negative integer UTC epoch seconds for an aware datetime."""
    epoch = int(require_utc(dt).timestamp())
    return _require_non_neg_int(epoch, "timestamp_utc")


def _to_raw_epoch(ts: int | datetime) -> int:
    if isinstance(ts, datetime):
        return to_epoch_utc(ts)
    return _require_non_neg_int(ts, "timestamp_utc")


def align_5m_floor(ts: int | datetime) -> int:
    """Floor a UTC epoch or aware datetime to the nearest 300s boundary."""
    epoch = _to_raw_epoch(ts)
    return epoch - (epoch % INTERVAL_SECONDS)


def align_5m_ceil(ts: int | datetime) -> int:
    """Ceil a UTC epoch or aware datetime to the nearest 300s boundary."""
    epoch = _to_raw_epoch(ts)
    rem = epoch % INTERVAL_SECONDS
    return epoch if rem == 0 else epoch + (INTERVAL_SECONDS - rem)


def validate_5m_timestamp(ts: int) -> int:
    """Ensure `ts` is a non-negative integer multiple of 300 UTC seconds."""
    epoch = _require_non_neg_int(ts, "timestamp_utc")
    if epoch % INTERVAL_SECONDS != 0:
        raise ValueError(f"timestamp_utc {epoch} is not aligned to {INTERVAL_SECONDS}s")
    return epoch


def utc_grid_5m(start_utc: int, end_utc: int) -> tuple[int, ...]:
    """Return half-open 5m UTC timestamps `[start_utc, end_utc)`.

    Half-open bounds tile adjacent days and 30d chunks with zero overlap.
    """
    start = validate_5m_timestamp(start_utc)
    end = validate_5m_timestamp(end_utc)
    if start > end:
        raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
    return tuple(range(start, end, INTERVAL_SECONDS))


def mw_to_kw(mw: float) -> float:
    """Convert megawatts to kilowatts, preserving signed values."""
    return _require_finite_float(mw, "mw") * 1000.0


def w_to_kw(watts: float) -> float:
    """Convert watts to kilowatts, preserving signed values."""
    return _require_finite_float(watts, "watts") / 1000.0
