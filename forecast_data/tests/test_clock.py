import unittest
from datetime import datetime, timezone

from forecast_data.boundaries.clock import Clock, SystemClock
from forecast_data.boundaries.http import HttpClient
from forecast_data.boundaries.object_store import ObjectStore
from forecast_data.sources.base import DataSource
from forecast_data.tests.fakes import FakeClock


class _DuckClock:
    """Duck-typed clock that does not inherit from `Clock`."""

    def now_utc(self) -> datetime:
        return datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)


class ClockTest(unittest.TestCase):
    def test_system_clock_returns_utc_datetime(self) -> None:
        clock = SystemClock()
        self.assertIsInstance(clock, Clock)
        self.assertEqual(clock.now_utc().tzinfo, timezone.utc)

    def test_fake_clock_conforms_to_abc_and_advances(self) -> None:
        start = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
        clock = FakeClock(start_utc=start)
        self.assertIsInstance(clock, Clock)
        self.assertEqual(clock.now_utc(), start)
        clock.advance(7.5)
        self.assertEqual(clock.now_utc(), datetime(2026, 12, 5, 12, 0, 7, 500000, tzinfo=timezone.utc))
        with self.assertRaises(ValueError):
            clock.advance(-1.0)
        with self.assertRaises(ValueError):
            FakeClock(start_utc=datetime(2026, 12, 5, 12, 0, 0))

    def test_abcs_are_nominal_and_cannot_be_instantiated(self) -> None:
        self.assertNotIsInstance(_DuckClock(), Clock)
        for abc_cls in (Clock, HttpClient, ObjectStore, DataSource):
            with self.assertRaises(TypeError):
                abc_cls()  # type: ignore[abstract]
