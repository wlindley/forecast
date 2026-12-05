"""Hand-written boundary fakes for forecast_data tests (no mocking frameworks).

User docs:
    Import `FakeClock` in unit tests to control UTC time deterministically.

Maintainer docs:
    Keep fakes minimal and faithful to their corresponding protocols in
    `forecast_data.boundaries`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone


class FakeClock:
    """Minimal deterministic `Clock` fake for unit tests."""

    def __init__(self, start_utc: datetime | None = None) -> None:
        if start_utc is None:
            start_utc = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
        if start_utc.tzinfo is None or start_utc.utcoffset() is None:
            raise ValueError("start_utc must be timezone-aware")
        self._now = start_utc.astimezone(timezone.utc)

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"advance seconds must be >= 0, got {seconds!r}")
        self._now += timedelta(seconds=seconds)
