"""History persistence boundary ABC and error type for `status_page`.

User docs:
    Import `HistoryStore` and `HistoryStoreError` from `status_page.boundaries`
    (or `status_page`) when implementing or faking append-only snapshot and
    time-series persistence.

Maintainer docs:
    Depends only on `status_page.models` and Python stdlib. Keeping the
    abstract persistence contract inside `status_page.boundaries` ensures
    `InMemoryHistoryStore` and other test fakes inherit directly from a
    boundary interface without depending on filesystem storage internals.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from status_page.models import HistoryPoint, SectionSnapshot


class HistoryStoreError(RuntimeError):
    """Raised when stored history files are corrupted or violate schema."""


class HistoryStore(ABC):
    """Abstract persistence boundary for latest section snapshots and history."""

    @abstractmethod
    def load_latest(self, section_id: str) -> SectionSnapshot | None: ...

    @abstractmethod
    def save_latest(self, snapshot: SectionSnapshot) -> None: ...

    @abstractmethod
    def load_history(self, section_id: str) -> tuple[HistoryPoint, ...]: ...

    @abstractmethod
    def append_history(self, section_id: str, point: HistoryPoint) -> bool: ...

    @abstractmethod
    def write_meta(self, updated_at: datetime) -> None: ...
