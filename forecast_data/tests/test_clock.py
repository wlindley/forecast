import unittest
from datetime import datetime, timezone

from forecast_data.boundaries.clock import Clock, SystemClock
from forecast_data.tests.fakes import FakeClock


class ClockTest(unittest.TestCase):
    def test_system_clock_returns_utc_monotonic_and_validates_sleep(self):
        clock = SystemClock()
        self.assertIsInstance(clock, Clock)
        now = clock.now_utc()
        self.assertEqual(now.tzinfo, timezone.utc)
        t0 = clock.monotonic()
        clock.sleep(0.0)
        self.assertGreaterEqual(clock.monotonic(), t0)
        with self.assertRaises(ValueError):
            clock.sleep(-0.1)

    def test_fake_clock_conforms_to_protocol_and_advances_on_sleep(self):
        start = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        clock = FakeClock(start_utc=start, monotonic_start=10.0)
        self.assertIsInstance(clock, Clock)
        clock.sleep(2.5)
        clock.sleep(5.0)
        self.assertEqual(clock.sleeps, [2.5, 5.0])
        self.assertEqual(clock.monotonic(), 17.5)
        self.assertEqual(clock.now_utc(), datetime(2026, 12, 5, 12, 0, 7, 500000, tzinfo=timezone.utc))
        with self.assertRaises(ValueError):
            clock.sleep(-1.0)
