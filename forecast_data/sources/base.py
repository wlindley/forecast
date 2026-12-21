from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from forecast_data.models import CatalogBatch, Entity, SourceBatch, SourceSpec


class SourceAuthError(RuntimeError):
    pass


class SourceNotConfiguredError(SourceAuthError):
    pass


@dataclass(frozen=True)
class BackfillUnit:
    cursor_key: str
    payload: object = None

    def __post_init__(self) -> None:
        if not isinstance(self.cursor_key, str) or not self.cursor_key.strip():
            raise ValueError(f"cursor_key must be a non-empty string, got {self.cursor_key!r}")


@dataclass(frozen=True)
class BackfillPlan:
    checkpoint_scope: str
    units: tuple[BackfillUnit, ...]
    entities: tuple[Entity, ...] = ()
    failed_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_scope, str) or not self.checkpoint_scope.strip():
            raise ValueError(f"checkpoint_scope must be non-empty, got {self.checkpoint_scope!r}")
        if isinstance(self.failed_count, bool) or self.failed_count < 0:
            raise ValueError(f"failed_count must be >= 0, got {self.failed_count!r}")


@dataclass(frozen=True)
class PollContext:
    now_utc: int
    cursor: str | None = None
    known_entities: tuple[Entity, ...] = ()
    overlap_minutes: int = 15
    lookback_minutes: int = 30
    active_within_days: int = 14
    workers: int = 1
    entity_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PollBatch:
    batch: SourceBatch
    succeeded_items: int = 1
    failed_items: int = 0
    new_cursor: str | None = None


@dataclass(frozen=True)
class ReconcileUnit:
    cursor_key: str
    trading_date: date
    start_utc: int
    end_utc: int
    backfill_scope: str = "backfill_day"
    backfill_cursor_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cursor_key, str) or not self.cursor_key.strip():
            raise ValueError(f"cursor_key must be non-empty, got {self.cursor_key!r}")
        if self.start_utc >= self.end_utc:
            raise ValueError(f"start_utc ({self.start_utc}) must be < end_utc ({self.end_utc})")


class DataSource(ABC):

    @property
    @abstractmethod
    def spec(self) -> SourceSpec: ...

    @property
    def is_live_configured(self) -> bool:
        return True

    @property
    def is_reconcile_configured(self) -> bool:
        return True

    @abstractmethod
    def fetch_catalog(self) -> CatalogBatch: ...

    @abstractmethod
    def plan_backfill(
        self,
        start_date: date,
        end_date: date,
        *,
        entity_ids: Sequence[str] | None = None,
        workers: int = 1,
        known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan: ...

    @abstractmethod
    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch: ...

    @abstractmethod
    def fetch_live(self, ctx: PollContext) -> PollBatch: ...

    @abstractmethod
    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]: ...

    @abstractmethod
    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None: ...
