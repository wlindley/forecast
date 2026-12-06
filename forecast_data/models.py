"""Canonical 5-minute UTC domain types, time helpers, unit conversions, and source specs.

User docs:
    Import `INTERVAL_SECONDS`, `SCHEMA_VERSION`, `SchemaVersionError`, `Quality`,
    `RollupAgg`, slug validators (`validate_source_id`, `validate_identifier`),
    time helpers (`require_utc`, `to_epoch_utc`, `align_5m_floor`,
    `align_5m_ceil`, `validate_5m_timestamp`, `utc_grid_5m`), power converters
    (`mw_to_kw`, `w_to_kw`), and canonical records (`Observation`, `Covariate`,
    `Entity`, `HierarchyEntry`, `CovariateSpec`, `HierarchyLevel`, `SourceSpec`,
    `SourceBatch`, `CatalogBatch`).

Maintainer docs:
    Leaf module in the `forecast_data` DAG (Python stdlib only, zero source-
    specific types). Invalid states are rejected at construction time: invalid
    slugs, naive datetimes, booleans (which subclass `int`), non-finite floats,
    invalid IANA timezones, and unaligned timestamps all raise `ValueError`.
    Signed loads are preserved because grid nodes can report net injection.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

INTERVAL_SECONDS = 300
SCHEMA_VERSION = 2
_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# Cache already-validated slugs so hot-path Observation/Covariate construction skips regex matching.
_VALID_SLUGS: set[str] = set()
RESERVED_LEVELS = frozenset({"entity", "fleet_total", "per_active_mean", "fixed_cohort"})


class SchemaVersionError(RuntimeError):
    """Raised when opening a pre-v2 SQLite database or Parquet partition."""


class Quality(str, Enum):
    LIVE = "live"
    RECONCILED = "reconciled"


class RollupAgg(str, Enum):
    """Aggregation rule when rolling up a covariate across multiple entities."""
    SUM = "sum"
    AVG = "avg"


def _require_non_neg_int(value: object, name: str) -> int:
    # Fast-path exact int (excludes bool, which subclasses int).
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if type(value) is float:
        if math.isfinite(value):
            return value
        raise ValueError(f"{name} must be finite, got {value!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_non_empty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_enum(value: object, enum_type: type[Enum], name: str) -> None:
    if not isinstance(value, enum_type):
        raise ValueError(f"{name} must be a {enum_type.__name__}, got {value!r}")


def _require_date(value: object, name: str) -> date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(f"{name} must be date, got {value!r}")
    return value


def validate_identifier(value: object, name: str = "identifier") -> str:
    """Validate a lowercase alphanumeric/underscore slug (`^[a-z][a-z0-9_]{0,63}$`)."""
    if type(value) is str and value in _VALID_SLUGS:
        return value
    if not isinstance(value, str) or not _SLUG_RE.match(value):
        raise ValueError(f"{name} must match ^[a-z][a-z0-9_]{{0,63}}$, got {value!r}")
    if type(value) is str and len(_VALID_SLUGS) < 1024:
        _VALID_SLUGS.add(value)
    return value


def validate_source_id(value: object) -> str:
    """Validate a canonical data source slug (e.g., `nz_emi`, `heatpump`)."""
    return validate_identifier(value, "source")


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
    return to_epoch_utc(ts) if isinstance(ts, datetime) else _require_non_neg_int(ts, "timestamp_utc")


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
    """Return half-open 5m UTC timestamps `[start_utc, end_utc)`."""
    start, end = validate_5m_timestamp(start_utc), validate_5m_timestamp(end_utc)
    if start > end:
        raise ValueError(f"start_utc ({start}) must be <= end_utc ({end})")
    return tuple(range(start, end, INTERVAL_SECONDS))


def mw_to_kw(mw: float) -> float:
    """Convert megawatts to kilowatts, preserving signed values."""
    return _require_finite_float(mw, "mw") * 1000.0


def w_to_kw(watts: float) -> float:
    """Convert watts to kilowatts, preserving signed values."""
    return _require_finite_float(watts, "watts") / 1000.0


def _epoch_year_month(timestamp_utc: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)
    return (dt.year, dt.month)


@dataclass(frozen=True, slots=True)
class Observation:
    """Single canonical 5-minute UTC load observation (kW, signed)."""
    timestamp_utc: int
    source: str
    entity_id: str
    load_kw: float | None
    is_missing: bool
    quality: Quality

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        validate_source_id(self.source)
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


@dataclass(frozen=True, slots=True)
class Covariate:
    """Single tall-format numeric covariate observation for any data source."""
    timestamp_utc: int
    source: str
    entity_id: str
    name: str
    value: float
    quality: Quality = Quality.RECONCILED

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        validate_source_id(self.source)
        _require_non_empty(self.entity_id, "entity_id")
        validate_identifier(self.name, "name")
        object.__setattr__(self, "value", _require_finite_float(self.value, "value"))
        _require_enum(self.quality, Quality, "quality")

    @property
    def timestamp_dt(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp_utc, tz=timezone.utc)

    @property
    def year_month(self) -> tuple[int, int]:
        return _epoch_year_month(self.timestamp_utc)


@dataclass(frozen=True)
class Entity:
    """Catalog entry for a metered entity belonging to any data source."""
    source: str
    entity_id: str
    name: str
    metadata: tuple[tuple[str, str], ...] = ()
    first_seen_utc: int | None = None
    last_seen_utc: int | None = None

    def __post_init__(self) -> None:
        validate_source_id(self.source)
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
class HierarchyEntry:
    """Effective-dated entity-to-group rollup edge for hierarchical sources."""
    source: str
    entity_id: str
    level: str
    group_key: str
    start_date: date
    end_date: date | None = None
    include_in_parent_rollup: bool = True

    def __post_init__(self) -> None:
        validate_source_id(self.source)
        _require_non_empty(self.entity_id, "entity_id")
        validate_identifier(self.level, "level")
        if self.level in RESERVED_LEVELS:
            raise ValueError(f"Hierarchy level cannot use reserved name: {self.level!r}")
        _require_non_empty(self.group_key, "group_key")
        _require_date(self.start_date, "start_date")
        if self.end_date is not None:
            _require_date(self.end_date, "end_date")
            if self.end_date < self.start_date:
                raise ValueError("end_date must be >= start_date")
        if not isinstance(self.include_in_parent_rollup, bool):
            raise ValueError("include_in_parent_rollup must be bool")

    def is_active_on(self, day: date) -> bool:
        return self.start_date <= day and (self.end_date is None or day <= self.end_date)


@dataclass(frozen=True)
class CovariateSpec:
    """Metadata describing one numeric covariate emitted by a data source."""
    name: str
    label: str
    rollup: RollupAgg
    plot_enabled: bool = True

    def __post_init__(self) -> None:
        validate_identifier(self.name, "name")
        _require_non_empty(self.label, "label")
        _require_enum(self.rollup, RollupAgg, "rollup")
        if not isinstance(self.plot_enabled, bool):
            raise ValueError("plot_enabled must be bool")


@dataclass(frozen=True)
class HierarchyLevel:
    """Metadata describing one rollup level in a hierarchical data source."""
    name: str
    label: str
    default_key: str | None = None

    def __post_init__(self) -> None:
        validate_identifier(self.name, "name")
        if self.name in RESERVED_LEVELS:
            raise ValueError(f"HierarchyLevel name cannot use reserved name: {self.name!r}")
        _require_non_empty(self.label, "label")
        if self.default_key is not None:
            _require_non_empty(self.default_key, "default_key")


@dataclass(frozen=True)
class SourceSpec:
    """Immutable declarative metadata describing a pluggable data source."""
    source_id: str
    display_name: str
    timezone: str
    earliest_date: date
    covariates: tuple[CovariateSpec, ...] = ()
    hierarchy_levels: tuple[HierarchyLevel, ...] = ()
    entity_level_label: str = "Entity"
    supports_fleet_modes: bool = False
    supports_live: bool = False
    supports_reconcile: bool = False
    default_workers: int = 1
    attribution: str = ""

    def __post_init__(self) -> None:
        validate_source_id(self.source_id)
        _require_non_empty(self.display_name, "display_name")
        _require_non_empty(self.timezone, "timezone")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {self.timezone!r}") from exc
        _require_date(self.earliest_date, "earliest_date")
        _require_non_empty(self.entity_level_label, "entity_level_label")
        _require_pos_int(self.default_workers, "default_workers")
        for flag in ("supports_fleet_modes", "supports_live", "supports_reconcile"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be bool")
        if len({c.name for c in self.covariates}) != len(self.covariates):
            raise ValueError("Duplicate covariate names in SourceSpec")
        if len({h.name for h in self.hierarchy_levels}) != len(self.hierarchy_levels):
            raise ValueError("Duplicate hierarchy level names in SourceSpec")

    @property
    def plot_covariates(self) -> tuple[CovariateSpec, ...]:
        return tuple(c for c in self.covariates if c.plot_enabled)

    @property
    def covariate_map(self) -> dict[str, CovariateSpec]:
        return {c.name: c for c in self.covariates}

    @property
    def hierarchy_level_map(self) -> dict[str, HierarchyLevel]:
        return {h.name: h for h in self.hierarchy_levels}

    @property
    def valid_levels(self) -> tuple[str, ...]:
        levels = [h.name for h in self.hierarchy_levels]
        if self.supports_fleet_modes:
            levels.extend(("fleet_total", "per_active_mean", "fixed_cohort"))
        levels.append("entity")
        return tuple(levels)

    @property
    def default_level(self) -> str:
        return self.valid_levels[0]


@dataclass(frozen=True)
class SourceBatch:
    """Uniform batch of observations, tall covariates, and entity updates."""
    observations: tuple[Observation, ...]
    covariates: tuple[Covariate, ...] = ()
    entities: tuple[Entity, ...] = ()


@dataclass(frozen=True)
class CatalogBatch:
    """Uniform catalog snapshot of entities and optional effective-dated hierarchy."""
    entities: tuple[Entity, ...]
    hierarchy: tuple[HierarchyEntry, ...] = ()
