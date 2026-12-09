"""Boundary tests for `forecast_common.clock`."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from forecast_common.clock import (
    Clock,
    SystemClock,
    format_iso_utc,
    parse_iso_utc,
    require_utc,
)


class _DuckClock:
    def now_utc(self) -> datetime:
        return datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)


class ClockTest(unittest.TestCase):
    def test_clock_abc_is_nominal_and_cannot_be_instantiated(self) -> None:
        self.assertNotIsInstance(_DuckClock(), Clock)
        with self.assertRaises(TypeError):
            Clock()  # type: ignore[abstract]

    def test_system_clock_returns_utc_datetime(self) -> None:
        clock = SystemClock()
        self.assertIsInstance(clock, Clock)
        now = clock.now_utc()
        self.assertEqual(now.tzinfo, timezone.utc)

    def test_require_utc_normalizes_offsets_and_rejects_naive_or_non_datetime(self) -> None:
        nzdt = timezone(timedelta(hours=13))
        dt = datetime(2026, 12, 8, 13, 30, 0, tzinfo=nzdt)
        normalized = require_utc(dt, "event_time")
        self.assertEqual(normalized, datetime(2026, 12, 8, 0, 30, 0, tzinfo=timezone.utc))
        self.assertEqual(normalized.tzinfo, timezone.utc)

        with self.assertRaisesRegex(ValueError, "event_time"):
            require_utc(datetime(2026, 12, 8, 0, 0, 0), "event_time")
        with self.assertRaisesRegex(ValueError, "timestamp"):
            require_utc("2026-12-08T00:00:00Z")  # type: ignore[arg-type]

    def test_format_and_parse_iso_utc_round_trip_and_reject_invalid(self) -> None:
        dt = datetime(2026, 12, 8, 5, 19, 36, tzinfo=timezone.utc)
        formatted = format_iso_utc(dt)
        self.assertEqual(formatted, "2026-12-08T05:19:36Z")
        self.assertEqual(parse_iso_utc(formatted), dt)
        self.assertEqual(parse_iso_utc("2026-12-08T05:19:36z"), dt)
        self.assertEqual(parse_iso_utc("2026-12-08T18:19:36+13:00"), dt)

        for bad in ("", "   ", "not-a-timestamp", "2026-12-08T05:19:36"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "created_at"):
                    parse_iso_utc(bad, "created_at")
        with self.assertRaisesRegex(ValueError, "created_at"):
            parse_iso_utc(12345, "created_at")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
