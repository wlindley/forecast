"""Clock boundary ABC and thin UTC wall-clock adapter for `status_page`.

User docs:
    Pass `SystemClock()` in production or a `Clock` subclass fake in tests
    to components that need deterministic UTC timestamps.

Maintainer docs:
    Leaf module in `status_page.boundaries` (stdlib-only). Keeping `Clock` to
    a single abstract `now_utc()` method keeps test fakes minimal.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone


class Clock(ABC):
    """Abstract UTC clock boundary."""

    @abstractmethod
    def now_utc(self) -> datetime: ...


class SystemClock(Clock):
    """Thin production `Clock` backed by `datetime.now(timezone.utc)`."""

    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)
