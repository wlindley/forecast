"""Clock boundary protocol and thin UTC wall-clock adapter.

User docs:
    Pass `SystemClock()` in production or a `Clock`-compatible fake in tests
    to components that inspect current UTC time.

Maintainer docs:
    Leaf module in `forecast_data.boundaries` (stdlib only). Keeping `Clock`
    to a single `now_utc()` method keeps test fakes minimal.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    def now_utc(self) -> datetime: ...


class SystemClock:
    """Thin production `Clock` backed by `datetime.now(timezone.utc)`."""

    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)
