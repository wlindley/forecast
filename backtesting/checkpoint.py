"""Resumable SQLite WAL checkpoint store and single-flight run lock for backtests.

User docs:
    Represent completed fold or trial work units with `WorkUnitKey` and
    `CompletedWorkUnit`, persist resumable run progress via `CheckpointStore`
    (`SqliteCheckpointStore` for durable WAL-backed runs or
    `InMemoryCheckpointStore` for fast unit tests), and guard single-flight
    execution on `agents-vm` with `RunLock`.

Maintainer docs:
    Leaf module in `backtesting` depending only on stdlib (`abc`, `errno`,
    `fcntl`, `json`, `os`, `pathlib`, `sqlite3`), `forecast_common.validation`,
    and `forecasting` (zero deep imports). `SqliteCheckpointStore` enforces
    schema v1 via `schema_meta`, `WITHOUT ROWID` tables, WAL journaling,
    `busy_timeout=30000`, and atomic transactions.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
    validate_path_id,
    validate_sha256_hex,
)
from forecasting import require_aligned_span


class CheckpointMismatchError(ValueError):
    """Raised when attempting to resume a `run_id` with a different `spec_sha256`."""


class BacktestLockError(RuntimeError):
    """Raised when another backtest process holds the exclusive run lock."""


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _parse_finite_json_object(payload_json: object) -> dict[str, Any]:
    if not isinstance(payload_json, str):
        raise ValueError(f"payload_json must be str, got {type(payload_json).__name__}")
    try:
        parsed = json.loads(payload_json, parse_constant=_reject_non_finite_json)
    except ValueError as exc:
        raise ValueError(f"payload_json must be a valid finite JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"payload_json must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def _validate_run_id(run_id: object) -> str:
    return validate_path_id(run_id, "run_id", max_len=128)


@dataclass(frozen=True)
class WorkUnitKey:
    """Unique deterministic key identifying one fold or Monte Carlo trial work unit."""

    model_alias: str
    series_id: str
    horizon_seconds: int
    target_quantile: float
    unit_index: int

    def __post_init__(self) -> None:
        validate_path_id(self.model_alias, "model_alias")
        require_non_empty_str(self.series_id, "series_id", trimmed=True)
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        q = require_finite_float(self.target_quantile, "target_quantile")
        if not (0.0 < q < 1.0):
            raise ValueError(f"target_quantile must be strictly in (0, 1), got {q!r}")
        object.__setattr__(self, "target_quantile", q)
        require_non_neg_int(self.unit_index, "unit_index")

    @property
    def sort_key(self) -> tuple[str, str, int, float, int]:
        return (self.model_alias, self.series_id, self.horizon_seconds, self.target_quantile, self.unit_index)


@dataclass(frozen=True)
class CompletedWorkUnit:
    """Immutable completed work-unit checkpoint payload with UTC completion timestamp."""

    key: WorkUnitKey
    payload_json: str
    completed_at_utc: int

    def __post_init__(self) -> None:
        if not isinstance(self.key, WorkUnitKey):
            raise ValueError(f"key must be WorkUnitKey, got {self.key!r}")
        _parse_finite_json_object(self.payload_json)
        require_non_neg_int(self.completed_at_utc, "completed_at_utc")

    @property
    def payload(self) -> dict[str, Any]:
        return _parse_finite_json_object(self.payload_json)


class CheckpointStore(ABC):
    """Abstract persistence contract for resumable backtesting runs and completed work units."""

    @abstractmethod
    def init_run(self, run_id: str, spec_sha256: str, created_utc: int) -> None: ...

    @abstractmethod
    def verify_resume(self, run_id: str, spec_sha256: str) -> None: ...

    @abstractmethod
    def record_completed(self, run_id: str, unit: CompletedWorkUnit) -> None: ...

    @abstractmethod
    def is_completed(self, run_id: str, key: WorkUnitKey) -> bool: ...

    @abstractmethod
    def list_completed(self, run_id: str) -> dict[WorkUnitKey, CompletedWorkUnit]: ...


class InMemoryCheckpointStore(CheckpointStore):
    """Zero-disk in-memory `CheckpointStore` counterpart for fast deterministic tests."""

    def __init__(self) -> None:
        self._runs: dict[str, str] = {}
        self._units: dict[str, dict[WorkUnitKey, CompletedWorkUnit]] = {}

    def init_run(self, run_id: str, spec_sha256: str, created_utc: int) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        require_non_neg_int(created_utc, "created_utc")
        existing = self._runs.get(rid)
        if existing is not None:
            if existing != digest:
                raise CheckpointMismatchError(
                    f"Run {rid!r} already exists with spec_sha256={existing!r}, got {digest!r}"
                )
            return
        self._runs[rid] = digest
        self._units[rid] = {}

    def verify_resume(self, run_id: str, spec_sha256: str) -> None:
        rid = _validate_run_id(run_id)
        digest = validate_sha256_hex(spec_sha256, "spec_sha256")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        if self._runs[rid] != digest:
            raise CheckpointMismatchError(
                f"Run {rid!r} spec_sha256 mismatch: stored {self._runs[rid]!r}, got {digest!r}"
            )

    def record_completed(self, run_id: str, unit: CompletedWorkUnit) -> None:
        rid = _validate_run_id(run_id)
        if not isinstance(unit, CompletedWorkUnit):
            raise TypeError(f"unit must be CompletedWorkUnit, got {type(unit).__name__}")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        self._units[rid][unit.key] = unit

    def is_completed(self, run_id: str, key: WorkUnitKey) -> bool:
        rid = _validate_run_id(run_id)
        if not isinstance(key, WorkUnitKey):
            raise TypeError(f"key must be WorkUnitKey, got {type(key).__name__}")
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        return key in self._units[rid]

    def list_completed(self, run_id: str) -> dict[WorkUnitKey, CompletedWorkUnit]:
        rid = _validate_run_id(run_id)
        if rid not in self._runs:
            raise KeyError(f"Unknown run_id: {rid!r}")
        units = self._units[rid]
        return {k: units[k] for k in sorted(units, key=lambda item: item.sort_key)}
