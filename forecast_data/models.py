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
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum

INTERVAL_SECONDS = 300


class Source(str, Enum):
    NZ_EMI = "nz_emi"
    HEATPUMP = "heatpump"


class Quality(str, Enum):
    LIVE = "live"
    RECONCILED = "reconciled"


class ReconciliationType(str, Enum):
    """NZ EMI NSP classification: grid (GN/GD/GG) vs embedded (EN/NP)."""
    GN = "GN"
    GD = "GD"
    GG = "GG"
    EN = "EN"
    NP = "NP"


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


def _require_non_empty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_enum(value: object, enum_type: type[Enum], name: str) -> None:
    if not isinstance(value, enum_type):
        raise ValueError(f"{name} must be a {enum_type.__name__}, got {value!r}")


def _require_optional_finite(value: object, name: str) -> float | None:
    return None if value is None else _require_finite_float(value, name)


def _epoch_year_month(timestamp_utc: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)
    return (dt.year, dt.month)


@dataclass(frozen=True)
class Observation:
    """Single canonical 5-minute UTC load observation (kW, signed)."""
    timestamp_utc: int
    source: Source
    entity_id: str
    load_kw: float | None
    is_missing: bool
    quality: Quality

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        _require_enum(self.source, Source, "source")
        _require_non_empty(self.entity_id, "entity_id")
        _require_enum(self.quality, Quality, "quality")
        if not isinstance(self.is_missing, bool):
            raise ValueError(f"is_missing must be bool, got {self.is_missing!r}")
        if self.is_missing and self.load_kw is not None:
            raise ValueError("Missing observation must have load_kw=None")
        if not self.is_missing:
            object.__setattr__(self, "load_kw", _require_finite_float(self.load_kw, "load_kw"))

    @property
    def timestamp_dt(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp_utc, tz=timezone.utc)

    @property
    def year_month(self) -> tuple[int, int]:
        return _epoch_year_month(self.timestamp_utc)


@dataclass(frozen=True)
class NzCovariate:
    """NZ EMI 5-minute covariate row (generation, price, dead/disconnected flags)."""
    timestamp_utc: int
    entity_id: str
    generation_kw: float | None = None
    price_nzd_per_mwh: float | None = None
    is_dead: bool = False
    is_disconnected: bool = False
    quality: Quality = Quality.RECONCILED

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        _require_non_empty(self.entity_id, "entity_id")
        _require_enum(self.quality, Quality, "quality")
        object.__setattr__(self, "generation_kw", _require_optional_finite(self.generation_kw, "generation_kw"))
        object.__setattr__(
            self, "price_nzd_per_mwh", _require_optional_finite(self.price_nzd_per_mwh, "price_nzd_per_mwh")
        )
        if not isinstance(self.is_dead, bool) or not isinstance(self.is_disconnected, bool):
            raise ValueError("is_dead and is_disconnected must be bool")

    @property
    def year_month(self) -> tuple[int, int]:
        return _epoch_year_month(self.timestamp_utc)


@dataclass(frozen=True)
class HeatpumpCovariate:
    """HeatpumpMonitor 5-minute covariate row (immersion, heat, temperatures)."""
    timestamp_utc: int
    entity_id: str
    immersion_kw: float | None = None
    heat_kw: float | None = None
    outside_temp_c: float | None = None
    room_temp_c: float | None = None
    quality: Quality = Quality.RECONCILED

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        _require_non_empty(self.entity_id, "entity_id")
        _require_enum(self.quality, Quality, "quality")
        for field in ("immersion_kw", "heat_kw", "outside_temp_c", "room_temp_c"):
            object.__setattr__(self, field, _require_optional_finite(getattr(self, field), field))

    @property
    def year_month(self) -> tuple[int, int]:
        return _epoch_year_month(self.timestamp_utc)


@dataclass(frozen=True)
class Entity:
    """Catalog entry for a HeatpumpMonitor system or NZ EMI POC."""
    source: Source
    entity_id: str
    name: str
    metadata: tuple[tuple[str, str], ...] = ()
    first_seen_utc: int | None = None
    last_seen_utc: int | None = None

    def __post_init__(self) -> None:
        _require_enum(self.source, Source, "source")
        _require_non_empty(self.entity_id, "entity_id")
        _require_non_empty(self.name, "name")
        if self.first_seen_utc is not None:
            _require_non_neg_int(self.first_seen_utc, "first_seen_utc")
        if self.last_seen_utc is not None:
            _require_non_neg_int(self.last_seen_utc, "last_seen_utc")
        if (self.first_seen_utc is not None and self.last_seen_utc is not None
                and self.first_seen_utc > self.last_seen_utc):
            raise ValueError("first_seen_utc must be <= last_seen_utc")
        pairs = tuple((_require_non_empty(k, "metadata key"), str(v)) for k, v in self.metadata)
        object.__setattr__(self, "metadata", pairs)

    @property
    def metadata_dict(self) -> dict[str, str]:
        return dict(self.metadata)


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
            _require_non_empty(getattr(self, field), field)
        _require_enum(self.island, Island, "island")
        _require_enum(self.reconciliation_type, ReconciliationType, "reconciliation_type")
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
        # Embedded networks (EN) are already metered inside their parent GXP;
        # excluding them from parent rollups prevents double-counting.
        return not self.is_embedded

    def is_active_on(self, day: date) -> bool:
        return self.start_date <= day and (self.end_date is None or day <= self.end_date)
