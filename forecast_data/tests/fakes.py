"""Hand-written boundary fakes for forecast_data tests (no mocking frameworks).

User docs:
    Import `FakeClock` in unit tests to control UTC time and record sleep
    intervals deterministically without real wall-clock delays.

Maintainer docs:
    Keep fakes minimal and faithful to their corresponding protocols in
    `forecast_data.boundaries`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone


class FakeClock:
    """Deterministic `Clock` fake that advances time on `sleep()`."""

    def __init__(self, start_utc: datetime | None = None, monotonic_start: float = 0.0) -> None:
        if start_utc is None:
            start_utc = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
        if start_utc.tzinfo is None or start_utc.utcoffset() is None:
            raise ValueError("start_utc must be timezone-aware")
        self._now = start_utc.astimezone(timezone.utc)
        self._monotonic = float(monotonic_start)
        self.sleeps: list[float] = []

    def now_utc(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._monotonic

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"sleep seconds must be >= 0, got {seconds!r}")
        self.sleeps.append(float(seconds))
        self._monotonic += seconds
        self._now += timedelta(seconds=seconds)
