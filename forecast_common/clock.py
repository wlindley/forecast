from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone


class Clock(ABC):

    @abstractmethod
    def now_utc(self) -> datetime: ...


class SystemClock(Clock):

    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)


def require_utc(dt: datetime, field_name: str = "timestamp") -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime")
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    return require_utc(dt, "timestamp").isoformat().replace("+00:00", "Z")


def parse_iso_utc(raw: str, field_name: str = "timestamp") -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {field_name}: {raw!r}") from exc
    return require_utc(parsed, field_name)
