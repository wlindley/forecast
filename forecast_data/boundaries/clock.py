"""Clock boundary protocol and real-time wall/monotonic adapter.

User docs:
    Pass `SystemClock()` in production or a `Clock`-compatible fake in tests
    to components that inspect current UTC time or sleep between retries.

Maintainer docs:
    Leaf module in `forecast_data.boundaries` (stdlib only). Keeping `now_utc`,
    `monotonic`, and `sleep` on one small protocol makes retry backoff and
    ingestion lookback windows fully deterministic in unit tests.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    def now_utc(self) -> datetime: ...
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Production `Clock` backed by UTC `datetime` and `time`."""

    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ValueError(f"sleep seconds must be a finite number, got {seconds!r}")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"sleep seconds must be finite and >= 0, got {seconds!r}")
        time.sleep(seconds)
