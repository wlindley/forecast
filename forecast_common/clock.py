"""Clock boundary ABC, UTC wall-clock adapter, and ISO-8601 UTC helpers.

User docs:
    Pass `SystemClock()` in production or `forecast_common.testing.FakeClock`
    in tests to any component requiring deterministic UTC timestamps. Use
    `require_utc`, `format_iso_utc`, and `parse_iso_utc` to normalize and
    serialize UTC timestamps consistently across packages.

Maintainer docs:
    Mutually independent stdlib-only leaf module in `forecast_common`. Keeping
    `Clock` to a single abstract `now_utc()` method minimizes test fake
    boilerplate while preserving nominal ABC enforcement.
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


def require_utc(dt: datetime, field_name: str = "timestamp") -> datetime:
    """Reject naive/non-datetime values and normalize aware datetimes to UTC."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime")
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC (`...Z`)."""
    return require_utc(dt, "timestamp").isoformat().replace("+00:00", "Z")


def parse_iso_utc(raw: str, field_name: str = "timestamp") -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp string into UTC."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {field_name}: {raw!r}") from exc
    return require_utc(parsed, field_name)
