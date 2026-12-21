from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from status_page.models import HistoryPoint, SectionSnapshot


class HistoryStoreError(RuntimeError):
    pass


class HistoryStore(ABC):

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

    def load_trace_raw(self, filename: str) -> str | None:
        del filename
        return None

    def save_trace_raw(self, filename: str, raw_json: str) -> None:
        del filename, raw_json
