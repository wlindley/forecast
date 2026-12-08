"""Immutable forecasting domain value types and self-validating contracts.

User docs:
    Import `HistorySpec`, `SeriesRef`, `HistoryPoint`, `CovariatePoint`,
    `SeriesHistory`, `ForecastContext`, `ForecastRequest`, `Forecast`,
    `ForecasterSpec`, `ArtifactProvenance`, and `ArtifactManifest` from this
    module (or from `forecasting`).

Maintainer docs:
    Leaf module in the `forecasting` DAG (depends only on stdlib and
    `forecast_data.models`). Every dataclass validates invariants at
    construction time so invalid states (unaligned timestamps, lookahead data,
    NaN/Inf, booleans masquerading as ints, path-traversal artifact IDs) are
    unrepresentable.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from forecast_data.models import (
    INTERVAL_SECONDS,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
)


MANIFEST_SCHEMA_VERSION = 1
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_ARTIFACT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_artifact_id(value: object) -> str:
    """Validate a path-safe artifact identifier (no slashes, leading dots, or `..`)."""
    if not isinstance(value, str) or not _ARTIFACT_ID_RE.match(value) or ".." in value:
        raise ValueError(f"artifact_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ without '..', got {value!r}")
    return value


def _require_non_neg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _require_aligned_span(value: object, name: str, *, allow_zero: bool = False) -> int:
    span = _require_non_neg_int(value, name)
    if not allow_zero and span == 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if span % INTERVAL_SECONDS != 0:
        raise ValueError(f"{name} ({span}) must be a multiple of {INTERVAL_SECONDS}s")
    return span


def _require_trimmed_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty trimmed string, got {value!r}")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _require_quantile(value: object, name: str = "target_quantile") -> float:
    q = _require_finite_float(value, name)
    if not (0.0 < q < 1.0):
        raise ValueError(f"{name} must be strictly in (0, 1), got {q!r}")
    return q


def _require_version(value: object, name: str = "version") -> str:
    if not isinstance(value, str) or not _VERSION_RE.match(value):
        raise ValueError(f"{name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,31}}$, got {value!r}")
    return value


def _require_kv_pairs(pairs: object, name: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(pairs, tuple):
        raise ValueError(f"{name} must be a tuple of (key, value) pairs, got {pairs!r}")
    seen: set[str] = set()
    validated: list[tuple[str, str]] = []
    for entry in pairs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid {name} entry: {entry!r}")
        k, v = _require_trimmed_str(entry[0], f"{name} key"), entry[1]
        if not isinstance(v, str):
            raise ValueError(f"{name} value for {k!r} must be str, got {v!r}")
        if k in seen:
            raise ValueError(f"Duplicate {name} key: {k!r}")
        seen.add(k)
        validated.append((k, v))
    return tuple(validated)


def _require_timezone(value: object, name: str = "timezone") -> str:
    tz = _require_trimmed_str(value, name)
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid IANA {name}: {tz!r}") from exc
    return tz


def _validate_ordered_points(
    points: object, expected_type: type[HistoryPoint] | type[CovariatePoint],
    start_utc: int, as_of_utc: int, name: str,
) -> None:
    if not isinstance(points, tuple):
        raise ValueError(f"{name} must be a tuple, got {type(points).__name__}")
    prev_ts: int | None = None
    for pt in points:
        if not isinstance(pt, expected_type):
            raise ValueError(f"{name} elements must be {expected_type.__name__}, got {pt!r}")
        if pt.timestamp_utc < start_utc or pt.timestamp_utc > as_of_utc:
            raise ValueError(f"{name} timestamp {pt.timestamp_utc} outside [{start_utc}, {as_of_utc}]")
        if prev_ts is not None and pt.timestamp_utc <= prev_ts:
            raise ValueError(f"{name} timestamps must be strictly ascending: {prev_ts} -> {pt.timestamp_utc}")
        prev_ts = pt.timestamp_utc


@dataclass(frozen=True)
class HistorySpec:
    """Declarative point-in-time history requirements for a forecaster.

    Window semantics (`INTERVAL_SECONDS = 300`):
      - `lookback_seconds == 0`    -> 0 slots (empty history)
      - `lookback_seconds == 300`  -> 1 slot: `[as_of_utc]`
      - `lookback_seconds == 3600` -> 12 slots: `[as_of_utc - 3300, ..., as_of_utc]`
    """

    lookback_seconds: int = 3600
    covariates: tuple[str, ...] = ()
    include_children: bool = False
    children_lookback_seconds: int | None = None

    def __post_init__(self) -> None:
        _require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=True)
        if not isinstance(self.covariates, tuple):
            raise ValueError(f"covariates must be a tuple of slugs, got {self.covariates!r}")
        validated = tuple(validate_identifier(c, "covariate") for c in self.covariates)
        if len(set(validated)) != len(validated):
            raise ValueError(f"Duplicate covariate names in HistorySpec: {validated!r}")
        if not isinstance(self.include_children, bool):
            raise ValueError(f"include_children must be bool, got {self.include_children!r}")
        if self.children_lookback_seconds is not None:
            if not self.include_children:
                raise ValueError("children_lookback_seconds requires include_children=True")
            child_lb = _require_aligned_span(
                self.children_lookback_seconds, "children_lookback_seconds", allow_zero=True
            )
            if child_lb > self.lookback_seconds:
                raise ValueError("children_lookback_seconds must be <= lookback_seconds")

    @property
    def lookback_steps(self) -> int:
        return self.lookback_seconds // INTERVAL_SECONDS

    @property
    def effective_children_lookback_seconds(self) -> int:
        if not self.include_children:
            return 0
        if self.children_lookback_seconds is not None:
            return self.children_lookback_seconds
        return self.lookback_seconds

    def to_dict(self) -> dict[str, object]:
        return {
            "lookback_seconds": self.lookback_seconds,
            "covariates": list(self.covariates),
            "include_children": self.include_children,
            "children_lookback_seconds": self.children_lookback_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> HistorySpec:
        raw_covs = data.get("covariates", ())
        if not isinstance(raw_covs, (list, tuple)):
            raise ValueError(f"covariates must be a list/tuple, got {raw_covs!r}")
        return cls(
            lookback_seconds=data["lookback_seconds"],  # type: ignore[arg-type]
            covariates=tuple(raw_covs),
            include_children=data["include_children"],  # type: ignore[arg-type]
            children_lookback_seconds=data.get("children_lookback_seconds"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SeriesRef:
    """Generic identifier targeting any series at any level in any source."""

    source: str
    level: str
    key: str | None = None
    cohort_before_utc: int | None = None

    def __post_init__(self) -> None:
        validate_source_id(self.source)
        validate_identifier(self.level, "level")
        if self.key is not None:
            _require_trimmed_str(self.key, "key")
        if self.cohort_before_utc is not None:
            validate_5m_timestamp(self.cohort_before_utc)
        self._validate_level_rules()

    def _validate_level_rules(self) -> None:
        if self.level == "entity":
            if self.key is None or self.cohort_before_utc is not None:
                raise ValueError("entity level requires key and forbids cohort_before_utc")
        elif self.level == "fixed_cohort":
            if self.cohort_before_utc is None or self.key is not None:
                raise ValueError("fixed_cohort level requires cohort_before_utc and forbids key")
        elif self.level in ("fleet_total", "per_active_mean"):
            if self.key is not None or self.cohort_before_utc is not None:
                raise ValueError(f"{self.level} level forbids key and cohort_before_utc")
        elif self.cohort_before_utc is not None:
            raise ValueError(f"cohort_before_utc is only valid for fixed_cohort, got level={self.level!r}")

    @property
    def canonical_id(self) -> str:
        if self.key is not None:
            return f"{self.source}/{self.level}/{self.key}"
        if self.cohort_before_utc is not None:
            return f"{self.source}/{self.level}/before:{self.cohort_before_utc}"
        return f"{self.source}/{self.level}"

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "level": self.level,
            "key": self.key,
            "cohort_before_utc": self.cohort_before_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SeriesRef:
        return cls(
            source=data["source"],  # type: ignore[arg-type]
            level=data["level"],  # type: ignore[arg-type]
            key=data.get("key"),  # type: ignore[arg-type]
            cohort_before_utc=data.get("cohort_before_utc"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class HistoryPoint:
    """Single aligned 5-minute observation point (signed load_kw, raw None if missing)."""

    timestamp_utc: int
    load_kw: float | None
    active_entities: int

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        _require_non_neg_int(self.active_entities, "active_entities")
        if self.load_kw is None:
            if self.active_entities != 0:
                raise ValueError("active_entities must be 0 when load_kw is None")
            return
        if self.active_entities == 0:
            raise ValueError("active_entities must be > 0 when load_kw is present")
        object.__setattr__(self, "load_kw", _require_finite_float(self.load_kw, "load_kw"))


@dataclass(frozen=True, slots=True)
class CovariatePoint:
    """Single aligned 5-minute numeric covariate point."""

    timestamp_utc: int
    value: float

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.timestamp_utc)
        object.__setattr__(self, "value", _require_finite_float(self.value, "value"))


@dataclass(frozen=True)
class SeriesHistory:
    """Point-in-time target and covariate history clamped to `[start_utc, as_of_utc]`."""

    series: SeriesRef
    start_utc: int
    as_of_utc: int
    points: tuple[HistoryPoint, ...]
    covariates: tuple[tuple[str, tuple[CovariatePoint, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.as_of_utc)
        if self.start_utc > self.as_of_utc + INTERVAL_SECONDS:
            raise ValueError(f"start_utc ({self.start_utc}) cannot exceed as_of_utc + {INTERVAL_SECONDS}")
        _validate_ordered_points(self.points, HistoryPoint, self.start_utc, self.as_of_utc, "points")
        self._validate_covariates()

    def _validate_covariates(self) -> None:
        if not isinstance(self.covariates, tuple):
            raise ValueError("covariates must be a tuple of (name, points) pairs")
        seen: set[str] = set()
        for entry in self.covariates:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError(f"Invalid covariate entry: {entry!r}")
            name, cov_points = entry
            validate_identifier(name, "covariate")
            if name in seen:
                raise ValueError(f"Duplicate covariate series: {name!r}")
            seen.add(name)
            _validate_ordered_points(cov_points, CovariatePoint, self.start_utc, self.as_of_utc, f"covariate {name!r}")

    @property
    def latest_valid(self) -> HistoryPoint | None:
        for pt in reversed(self.points):
            if pt.load_kw is not None:
                return pt
        return None

    @property
    def valid_count(self) -> int:
        return sum(1 for pt in self.points if pt.load_kw is not None)

    @property
    def covariate_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.covariates)

    def covariate(self, name: str) -> tuple[CovariatePoint, ...]:
        for cov_name, cov_points in self.covariates:
            if cov_name == name:
                return cov_points
        raise KeyError(name)

    def as_dense_grid(self) -> tuple[HistoryPoint, ...]:
        """Materialize a uniform 5-minute grid with `HistoryPoint(ts, None, 0)` for gaps."""
        if self.start_utc > self.as_of_utc:
            return ()
        by_ts = {pt.timestamp_utc: pt for pt in self.points}
        return tuple(
            by_ts.get(ts, HistoryPoint(ts, None, 0))
            for ts in range(self.start_utc, self.as_of_utc + INTERVAL_SECONDS, INTERVAL_SECONDS)
        )


@dataclass(frozen=True)
class ForecastContext:
    """Immutable point-in-time inputs delivered to a forecaster (structurally leak-free)."""

    series: SeriesRef
    as_of_utc: int
    timezone: str
    target: SeriesHistory
    children: tuple[SeriesHistory, ...] = ()
    cohort_size: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        validate_5m_timestamp(self.as_of_utc)
        _require_timezone(self.timezone)
        if not isinstance(self.target, SeriesHistory):
            raise ValueError(f"target must be SeriesHistory, got {self.target!r}")
        if self.target.series != self.series:
            raise ValueError(f"target.series ({self.target.series}) != series ({self.series})")
        if self.target.as_of_utc > self.as_of_utc:
            raise ValueError(f"target.as_of_utc ({self.target.as_of_utc}) > as_of_utc ({self.as_of_utc})")
        if self.cohort_size is not None:
            _require_non_neg_int(self.cohort_size, "cohort_size")
        self._validate_children()

    def _validate_children(self) -> None:
        if not isinstance(self.children, tuple):
            raise ValueError("children must be a tuple of SeriesHistory")
        seen: set[SeriesRef] = set()
        for child in self.children:
            if not isinstance(child, SeriesHistory):
                raise ValueError(f"child must be SeriesHistory, got {child!r}")
            if child.series.source != self.series.source or child.series.level != "entity":
                raise ValueError(f"child must be an entity in {self.series.source!r}, got {child.series!r}")
            if child.as_of_utc > self.as_of_utc:
                raise ValueError(f"child.as_of_utc ({child.as_of_utc}) > as_of_utc ({self.as_of_utc})")
            if child.series in seen:
                raise ValueError(f"Duplicate child series: {child.series!r}")
            seen.add(child.series)


@dataclass(frozen=True)
class ForecastRequest:
    """Parameters for a single point/quantile forecast at `origin_utc + horizon_seconds`."""

    origin_utc: int
    horizon_seconds: int = 3600
    target_quantile: float = 0.999

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.origin_utc)
        _require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))

    @property
    def target_utc(self) -> int:
        return self.origin_utc + self.horizon_seconds

    @property
    def horizon_steps(self) -> int:
        return self.horizon_seconds // INTERVAL_SECONDS


@dataclass(frozen=True)
class Forecast:
    """Validated scalar forecast emitted for a single `(series, target_utc)` slot."""

    series: SeriesRef
    origin_utc: int
    horizon_seconds: int
    target_quantile: float
    predicted_kw: float
    model_name: str
    model_version: str = "1"
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        validate_5m_timestamp(self.origin_utc)
        _require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))
        object.__setattr__(self, "predicted_kw", _require_finite_float(self.predicted_kw, "predicted_kw"))
        validate_identifier(self.model_name, "model_name")
        _require_version(self.model_version, "model_version")
        _require_kv_pairs(self.metadata, "metadata")

    @property
    def target_utc(self) -> int:
        return self.origin_utc + self.horizon_seconds

    @property
    def metadata_dict(self) -> dict[str, str]:
        return dict(self.metadata)


@dataclass(frozen=True)
class ForecasterSpec:
    """Immutable declarative metadata describing a forecaster and its inference history."""

    name: str
    version: str
    history: HistorySpec
    description: str = ""

    def __post_init__(self) -> None:
        validate_identifier(self.name, "name")
        _require_version(self.version, "version")
        if not isinstance(self.history, HistorySpec):
            raise ValueError(f"history must be HistorySpec, got {self.history!r}")
        if not isinstance(self.description, str):
            raise ValueError(f"description must be str, got {self.description!r}")


@dataclass(frozen=True)
class ArtifactProvenance:
    """Caller-supplied training provenance for persisting a fitted `Forecaster`."""

    artifact_id: str
    series: SeriesRef
    trained_as_of_utc: int
    horizon_seconds: int
    target_quantile: float
    created_utc: int
    tags: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        validate_artifact_id(self.artifact_id)
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        validate_5m_timestamp(self.trained_as_of_utc)
        _require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))
        _require_non_neg_int(self.created_utc, "created_utc")
        _require_kv_pairs(self.tags, "tags")

    @property
    def tags_dict(self) -> dict[str, str]:
        return dict(self.tags)


@dataclass(frozen=True)
class ArtifactManifest:
    """Self-describing JSON manifest for a persisted fitted `Forecaster` artifact."""

    artifact_id: str
    model_name: str
    model_version: str
    format_version: str
    series: SeriesRef
    trained_as_of_utc: int
    horizon_seconds: int
    target_quantile: float
    history: HistorySpec
    created_utc: int
    payload_sha256: str
    payload_bytes: int
    tags: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        validate_artifact_id(self.artifact_id)
        validate_identifier(self.model_name, "model_name")
        _require_version(self.model_version, "model_version")
        _require_version(self.format_version, "format_version")
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        validate_5m_timestamp(self.trained_as_of_utc)
        _require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", _require_quantile(self.target_quantile))
        if not isinstance(self.history, HistorySpec):
            raise ValueError(f"history must be HistorySpec, got {self.history!r}")
        _require_non_neg_int(self.created_utc, "created_utc")
        if not isinstance(self.payload_sha256, str) or not _SHA256_RE.match(self.payload_sha256):
            raise ValueError(f"payload_sha256 must be 64 lowercase hex chars, got {self.payload_sha256!r}")
        _require_non_neg_int(self.payload_bytes, "payload_bytes")
        _require_kv_pairs(self.tags, "tags")

    @property
    def tags_dict(self) -> dict[str, str]:
        return dict(self.tags)

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "artifact_id": self.artifact_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "format_version": self.format_version,
            "series": self.series.to_dict(),
            "trained_as_of_utc": self.trained_as_of_utc,
            "horizon_seconds": self.horizon_seconds,
            "target_quantile": self.target_quantile,
            "history": self.history.to_dict(),
            "created_utc": self.created_utc,
            "payload_sha256": self.payload_sha256,
            "payload_bytes": self.payload_bytes,
            "tags": [[k, v] for k, v in self.tags],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ArtifactManifest:
        if data.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported manifest_schema_version: {data.get('manifest_schema_version')!r}")
        raw_tags = data.get("tags", ())
        if not isinstance(raw_tags, (list, tuple)) or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in raw_tags):
            raise ValueError(f"Invalid tags payload: {raw_tags!r}")
        return cls(
            artifact_id=data["artifact_id"],  # type: ignore[arg-type]
            model_name=data["model_name"],  # type: ignore[arg-type]
            model_version=data["model_version"],  # type: ignore[arg-type]
            format_version=data["format_version"],  # type: ignore[arg-type]
            series=SeriesRef.from_dict(data["series"]),  # type: ignore[arg-type]
            trained_as_of_utc=data["trained_as_of_utc"],  # type: ignore[arg-type]
            horizon_seconds=data["horizon_seconds"],  # type: ignore[arg-type]
            target_quantile=data["target_quantile"],  # type: ignore[arg-type]
            history=HistorySpec.from_dict(data["history"]),  # type: ignore[arg-type]
            created_utc=data["created_utc"],  # type: ignore[arg-type]
            payload_sha256=data["payload_sha256"],  # type: ignore[arg-type]
            payload_bytes=data["payload_bytes"],  # type: ignore[arg-type]
            tags=tuple((pair[0], pair[1]) for pair in raw_tags),
        )
