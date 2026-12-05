import math
import unittest
from datetime import datetime, timedelta, timezone

from forecast_data.models import (
    INTERVAL_SECONDS, Island, Quality, ReconciliationType, Source,
    align_5m_ceil, align_5m_floor, mw_to_kw, require_utc, to_epoch_utc,
    utc_grid_5m, validate_5m_timestamp, w_to_kw,
)


class TimeHelpersTest(unittest.TestCase):
    def test_require_utc_converts_aware_offset_and_rejects_naive(self):
        nzdt = timezone(timedelta(hours=13))
        dt = datetime(2026, 12, 5, 13, 5, 0, tzinfo=nzdt)
        self.assertEqual(require_utc(dt), datetime(2026, 12, 5, 0, 5, 0, tzinfo=timezone.utc))
        with self.assertRaises(ValueError):
            require_utc(datetime(2026, 12, 5, 0, 5, 0))

    def test_to_epoch_utc_matches_expected_seconds(self):
        dt = datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc)
        self.assertEqual(to_epoch_utc(dt), 1767225900)
        with self.assertRaises(ValueError):
            to_epoch_utc(datetime(2026, 1, 1, 0, 5, 0))

    def test_align_5m_floor_and_ceil_with_ints_and_datetimes(self):
        self.assertEqual((INTERVAL_SECONDS, align_5m_floor(600), align_5m_floor(899)), (300, 600, 600))
        self.assertEqual((align_5m_ceil(600), align_5m_ceil(601)), (600, 900))
        dt = datetime(1970, 1, 1, 0, 10, 1, tzinfo=timezone.utc)
        self.assertEqual((align_5m_floor(dt), align_5m_ceil(dt)), (600, 900))

    def test_align_rejects_bool_negative_and_naive_datetime(self):
        for fn in (align_5m_floor, align_5m_ceil):
            for bad in (True, False, -1, 1.5, datetime(2026, 1, 1, 0, 0)):
                with self.subTest(fn=fn.__name__, bad=bad), self.assertRaises(ValueError):
                    fn(bad)

    def test_validate_5m_timestamp_accepts_aligned_and_rejects_invalid(self):
        self.assertEqual((validate_5m_timestamp(0), validate_5m_timestamp(1767225900)), (0, 1767225900))
        for bad in (-300, 1, 297, 301, True, False, 300.0, "300"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_5m_timestamp(bad)

    def test_utc_grid_5m_half_open_and_dst_day_lengths(self):
        self.assertEqual((utc_grid_5m(600, 600), utc_grid_5m(600, 1500)), ((), (600, 900, 1200)))
        # Normal 24h day = 288, spring-forward 23h = 276, fall-back 25h = 300.
        self.assertEqual(
            (len(utc_grid_5m(0, 86400)), len(utc_grid_5m(0, 23 * 3600)), len(utc_grid_5m(0, 25 * 3600))),
            (288, 276, 300),
        )

    def test_utc_grid_5m_rejects_unaligned_or_reversed_bounds(self):
        for start, end in ((1, 600), (0, 599), (900, 600)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                utc_grid_5m(start, end)


class UnitConversionAndEnumTest(unittest.TestCase):
    def test_mw_and_w_to_kw_preserve_sign_and_precision(self):
        self.assertAlmostEqual(mw_to_kw(1.25), 1250.0)
        self.assertAlmostEqual(mw_to_kw(-3.8), -3800.0)
        self.assertEqual(mw_to_kw(0), 0.0)
        self.assertAlmostEqual(w_to_kw(2500), 2.5)
        self.assertAlmostEqual(w_to_kw(-125.0), -0.125)

    def test_unit_conversions_reject_non_finite_and_bool(self):
        for fn in (mw_to_kw, w_to_kw):
            for bad in (True, False, math.nan, math.inf, -math.inf, "1.0"):
                with self.subTest(fn=fn.__name__, bad=bad), self.assertRaises(ValueError):
                    fn(bad)

    def test_domain_enum_values(self):
        self.assertEqual((Source.NZ_EMI.value, Source.HEATPUMP.value), ("nz_emi", "heatpump"))
        self.assertEqual((Quality.LIVE.value, Quality.RECONCILED.value), ("live", "reconciled"))
        self.assertEqual((ReconciliationType.GN.value, ReconciliationType.EN.value), ("GN", "EN"))
        self.assertEqual((Island.NI.value, Island.SI.value), ("NI", "SI"))
