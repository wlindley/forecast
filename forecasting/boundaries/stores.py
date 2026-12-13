"""Abstract store boundaries and immutable records for active-forecaster state.

User docs:
    Construct `ActiveForecasterEntry` and `IssuedForecastRecord` records and
    program against `ForecasterScheduleStore` and `ForecastLogStore` ABCs for
    recording weekend-only forecaster switches and write-once issued forecasts.

Maintainer docs:
    Depends only on stdlib, `forecast_common.validation`, `forecast_data`,
    `forecasting.canonical`, and `forecasting.models` (zero SQLite or DuckDB
    imports). Every record validates invariants at construction so weekdays,
    unaligned timestamps, non-finite floats, and malformed IDs cannot exist.
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)
from forecast_data import validate_5m_timestamp, validate_identifier
from forecasting.canonical import (
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    format_pacific_iso,
    require_pacific_weekend,
)
from forecasting.models import (
    require_aligned_span,
    require_quantile,
    require_version,
    validate_artifact_id,
)

ParamValue = str | int | float | bool
_FORECASTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")
_MAX_REASON_LEN = 240


def validate_forecaster_id(value: object) -> str:
    """Validate a path-safe forecaster identifier (e.g. `persistence@1`, <= 128 chars)."""
    if not isinstance(value, str) or ".." in value or not _FORECASTER_ID_RE.match(value):
        raise ValueError(
            f"forecaster_id must match ^[A-Za-z0-9][A-Za-z0-9._@-]{{0,127}}$ with no '..', got {value!r}"
        )
    return value


def _validate_param_value(key: str, value: object) -> ParamValue:
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"params[{key!r}] must be finite, got {value!r}")
        return value
    raise ValueError(f"params[{key!r}] must be bool|int|float|str, got {type(value).__name__}")


def normalize_params(pairs: object) -> tuple[tuple[str, ParamValue], ...]:
    """Validate and deterministically sort `(key, scalar_value)` parameter pairs."""
    if not isinstance(pairs, tuple):
        raise ValueError(f"params must be a tuple of (key, value) pairs, got {type(pairs).__name__}")
    seen: set[str] = set()
    validated: list[tuple[str, ParamValue]] = []
    for entry in pairs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid params entry: {entry!r}")
        key = require_non_empty_str(entry[0], "params key", trimmed=True)
        if key in seen:
            raise ValueError(f"Duplicate params key: {key!r}")
        seen.add(key)
        validated.append((key, _validate_param_value(key, entry[1])))
    validated.sort(key=lambda kv: kv[0])
    return tuple(validated)


def _validate_reason(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"reason must be str, got {type(value).__name__}")
    trimmed = value.strip()
    if len(trimmed) > _MAX_REASON_LEN:
        raise ValueError(f"reason must be <= {_MAX_REASON_LEN} chars, got {len(trimmed)}")
    return trimmed


@dataclass(frozen=True)
class ActiveForecasterEntry:
    """One append-only Pacific-weekend transition in the global active-forecaster timeline."""

    effective_from_utc: int
    forecaster_id: str
    model_name: str
    model_version: str
    params: tuple[tuple[str, ParamValue], ...] = ()
    artifact_id: str | None = None
    recorded_at_utc: int = 0
    reason: str = ""

    def __post_init__(self) -> None:
        require_pacific_weekend(self.effective_from_utc, "effective_from_utc")
        validate_forecaster_id(self.forecaster_id)
        validate_identifier(self.model_name, "model_name")
        require_version(self.model_version, "model_version")
        object.__setattr__(self, "params", normalize_params(self.params))
        if self.artifact_id is not None:
            validate_artifact_id(self.artifact_id)
        require_non_neg_int(self.recorded_at_utc, "recorded_at_utc")
        object.__setattr__(self, "reason", _validate_reason(self.reason))

    @property
    def identity_key(self) -> tuple[str, str, tuple[tuple[str, ParamValue], ...], str | None]:
        """Identity tuple shared with `CandidateRecord` to detect active-model equality."""
        return (self.model_name, self.model_version, self.params, self.artifact_id)

    @property
    def params_dict(self) -> dict[str, ParamValue]:
        return dict(self.params)

    @property
    def effective_from_pacific(self) -> str:
        return format_pacific_iso(self.effective_from_utc)

    def to_dict(self) -> dict[str, object]:
        return {
            "effective_from_utc": self.effective_from_utc,
            "effective_from_pacific": self.effective_from_pacific,
            "forecaster_id": self.forecaster_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "params": self.params_dict,
            "artifact_id": self.artifact_id,
            "recorded_at_utc": self.recorded_at_utc,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ActiveForecasterEntry:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for ActiveForecasterEntry, got {type(data).__name__}")
        raw_params = data.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise ValueError(f"params must be a mapping, got {type(raw_params).__name__}")
        for required in ("effective_from_utc", "forecaster_id", "model_name", "model_version"):
            if required not in data:
                raise ValueError(f"Missing required field {required!r} in ActiveForecasterEntry")
        return cls(
            effective_from_utc=data["effective_from_utc"],  # type: ignore[arg-type]
            forecaster_id=data["forecaster_id"],  # type: ignore[arg-type]
            model_name=data["model_name"],  # type: ignore[arg-type]
            model_version=data["model_version"],  # type: ignore[arg-type]
            params=tuple(raw_params.items()),
            artifact_id=data.get("artifact_id"),  # type: ignore[arg-type]
            recorded_at_utc=data.get("recorded_at_utc", 0),  # type: ignore[arg-type]
            reason=data.get("reason", ""),  # type: ignore[arg-type]
        )


class ForecasterScheduleStore(ABC):
    """Append-only persistence boundary for Pacific-weekend active-forecaster transitions."""

    @abstractmethod
    def list_entries(self) -> tuple[ActiveForecasterEntry, ...]: ...

    @abstractmethod
    def latest(self) -> ActiveForecasterEntry | None: ...

    @abstractmethod
    def active_at(self, origin_utc: int) -> ActiveForecasterEntry | None: ...

    @abstractmethod
    def append(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry: ...


@dataclass(frozen=True, slots=True)
class IssuedForecastRecord:
    """Immutable write-once record of one forecast emitted at `origin_utc` for `target_utc`."""

    series_id: str
    origin_utc: int
    horizon_seconds: int
    target_quantile: float
    forecaster_id: str
    model_name: str
    model_version: str
    predicted_kw: float | None
    issued_at_utc: int
    is_backfill: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.series_id, "series_id", trimmed=True)
        validate_5m_timestamp(self.origin_utc)
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", require_quantile(self.target_quantile))
        validate_forecaster_id(self.forecaster_id)
        validate_identifier(self.model_name, "model_name")
        require_version(self.model_version, "model_version")
        if self.predicted_kw is not None:
            object.__setattr__(self, "predicted_kw", require_finite_float(self.predicted_kw, "predicted_kw"))
        require_non_neg_int(self.issued_at_utc, "issued_at_utc")
        if not isinstance(self.is_backfill, bool):
            raise ValueError(f"is_backfill must be bool, got {type(self.is_backfill).__name__}")

    @property
    def target_utc(self) -> int:
        return self.origin_utc + self.horizon_seconds

    @property
    def abstained(self) -> bool:
        return self.predicted_kw is None


class ForecastLogStore(ABC):
    """Write-once persistence boundary for issued point/quantile forecasts."""

    @abstractmethod
    def record_many(self, records: Sequence[IssuedForecastRecord]) -> int: ...

    @abstractmethod
    def existing_origins(
        self,
        series_id: str,
        start_origin_utc: int,
        end_origin_utc: int,
        *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
        target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> frozenset[int]: ...

    @abstractmethod
    def read_by_target_range(
        self,
        series_id: str,
        start_target_utc: int,
        end_target_utc: int,
        *,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
        target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> tuple[IssuedForecastRecord, ...]: ...

    @abstractmethod
    def latest_origin_utc(self, series_id: str | None = None) -> int | None: ...
