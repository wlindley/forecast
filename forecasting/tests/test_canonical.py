from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_HORIZON_SECONDS_TUPLE,
    CANONICAL_HORIZONS,
    CANONICAL_TARGET_QUANTILE,
    CANONICAL_TIMEZONE,
    HORIZON_1H_SECONDS,
    HORIZON_1M_SECONDS,
    HORIZON_1W_SECONDS,
    PACIFIC_ZONE,
    CanonicalHorizon,
    CanonicalSeriesTarget,
    PromotionRole,
    ScheduleRuleError,
    canonical_horizon_by_seconds,
    canonical_horizon_by_slug,
    canonical_target_by_id,
    format_horizon_slug,
    format_pacific_iso,
    is_pacific_weekend,
    parse_horizon_seconds,
    previous_pacific_saturday_utc,
    require_pacific_weekend,
)
from forecasting.models import SeriesRef

_PT = ZoneInfo("America/Los_Angeles")


def _pt_epoch(year: int, month: int, day: int, hour: int = 0, minute: int = 0, *, fold: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, 0, tzinfo=_PT, fold=fold)
    return int(dt.timestamp())


class CanonicalConstantsTest(unittest.TestCase):
    def test_canonical_constants_and_targets(self) -> None:
        self.assertEqual(CANONICAL_TIMEZONE, "America/Los_Angeles")
        self.assertEqual(PACIFIC_ZONE, ZoneInfo("America/Los_Angeles"))
        self.assertEqual(CANONICAL_HORIZON_SECONDS, 3600)
        self.assertEqual(HORIZON_1H_SECONDS, 3600)
        self.assertEqual(HORIZON_1W_SECONDS, 604800)
        self.assertEqual(HORIZON_1M_SECONDS, 2592000)
        self.assertEqual(CANONICAL_HORIZON_SECONDS_TUPLE, (3600, 604800, 2592000))
        self.assertEqual(tuple(h.slug for h in CANONICAL_HORIZONS), ("1h", "1w", "1m"))
        self.assertEqual(canonical_horizon_by_seconds(3600), CANONICAL_HORIZONS[0])
        self.assertEqual(canonical_horizon_by_seconds(604800), CANONICAL_HORIZONS[1])
        self.assertEqual(canonical_horizon_by_seconds(2592000), CANONICAL_HORIZONS[2])
        self.assertIsNone(canonical_horizon_by_seconds(7200))
        self.assertEqual(canonical_horizon_by_slug("1W"), CANONICAL_HORIZONS[1])
        self.assertIsNone(canonical_horizon_by_slug("2w"))
        self.assertEqual(parse_horizon_seconds("1h"), 3600)
        self.assertEqual(parse_horizon_seconds("1w"), 604800)
        self.assertEqual(parse_horizon_seconds("1m"), 2592000)
        self.assertEqual(parse_horizon_seconds("7200"), 7200)
        self.assertEqual(parse_horizon_seconds(3600), 3600)
        self.assertEqual(format_horizon_slug(3600), "1h")
        self.assertEqual(format_horizon_slug(604800), "1w")
        self.assertEqual(format_horizon_slug(2592000), "1m")
        self.assertEqual(format_horizon_slug(86400), "1d")
        self.assertEqual(format_horizon_slug(7200), "2h")
        self.assertEqual(format_horizon_slug(900), "15m")
        self.assertEqual(CANONICAL_TARGET_QUANTILE, 0.999)
        self.assertEqual(len(CANONICAL_BENCHMARK_TARGETS), 15)

    def test_canonical_benchmark_targets_composition(self) -> None:
        hp, nz, *rest = CANONICAL_BENCHMARK_TARGETS
        nz_regions, nyiso_targets = rest[:7], rest[7:]
        self.assertEqual(hp.series, SeriesRef("heatpump", "fleet_total"))
        self.assertEqual(hp.series_id, "heatpump/fleet_total")
        self.assertEqual((hp.normalize_by_active_entities, hp.promotion_role), (True, PromotionRole.GATING))
        self.assertEqual(nz.series, SeriesRef("nz_emi", "total", key="NZ"))
        self.assertEqual(nz.series_id, "nz_emi/total/NZ")
        self.assertEqual((nz.normalize_by_active_entities, nz.promotion_role), (False, PromotionRole.GATING))
        self.assertEqual(len(nz_regions), 7)
        self.assertTrue(all(r.series.source == "nz_emi" and r.series.level == "region" for r in nz_regions))
        self.assertTrue(all(r.normalize_by_active_entities is False and r.promotion_role is PromotionRole.WARMUP for r in nz_regions))
        expected_nyiso = (
            "nyiso/total/NYCA",
            "nyiso/zone/N.Y.C.",
            "nyiso/zone/LONGIL",
            "nyiso/zone/WEST",
            "nyiso/zone/NORTH",
            "nyiso/zone/CAPITL",
        )
        self.assertEqual(tuple(t.series_id for t in nyiso_targets), expected_nyiso)
        self.assertTrue(all(t.normalize_by_active_entities is False and t.promotion_role is PromotionRole.WARMUP for t in nyiso_targets))
        self.assertIsNotNone(canonical_target_by_id("nyiso/total/NYCA"))
        self.assertIsNotNone(canonical_target_by_id("nyiso/zone/N.Y.C."))

    def test_canonical_horizon_and_series_target_reject_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            CanonicalHorizon("bad slug", 3600, "1h", "1h")
        with self.assertRaises(ValueError):
            CanonicalHorizon("1h", 0, "1h", "1h")
        with self.assertRaises(ValueError):
            CanonicalHorizon("1h", 350, "1h", "1h")
        with self.assertRaises(ValueError):
            CanonicalHorizon("1h", 3600, "  ", "1h")
        with self.assertRaises(ValueError):
            CanonicalHorizon("1h", 3600, "1 Hour", "")
        with self.assertRaises(ValueError):
            canonical_horizon_by_seconds(0)
        with self.assertRaises(ValueError):
            canonical_horizon_by_slug(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_horizon_seconds("bogus")
        with self.assertRaises(ValueError):
            parse_horizon_seconds(True)
        with self.assertRaises(ValueError):
            parse_horizon_seconds(150)
        with self.assertRaises(ValueError):
            format_horizon_slug(150)

        ref = SeriesRef("heatpump", "fleet_total")
        with self.assertRaises(ValueError):
            CanonicalSeriesTarget("not-a-ref", "Label", "Short")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CanonicalSeriesTarget(ref, "  ", "Short")
        with self.assertRaises(ValueError):
            CanonicalSeriesTarget(ref, "Label ", "Short")
        with self.assertRaises(ValueError):
            CanonicalSeriesTarget(ref, "Label", "")


class PacificWeekendAndTimeHelpersTest(unittest.TestCase):
    def test_weekend_boundaries_in_pst_and_pdt(self) -> None:
        fri_2355 = _pt_epoch(2026, 12, 4, 23, 55)
        sat_0000 = _pt_epoch(2026, 12, 5, 0, 0)
        sun_2355 = _pt_epoch(2026, 12, 6, 23, 55)
        mon_0000 = _pt_epoch(2026, 12, 7, 0, 0)

        self.assertFalse(is_pacific_weekend(fri_2355))
        self.assertTrue(is_pacific_weekend(sat_0000))
        self.assertTrue(is_pacific_weekend(sun_2355))
        self.assertFalse(is_pacific_weekend(mon_0000))

        sat_pdt = _pt_epoch(2026, 7, 4, 0, 0)
        self.assertTrue(is_pacific_weekend(sat_pdt))
        self.assertEqual(require_pacific_weekend(sat_pdt), sat_pdt)

        with self.assertRaises(ScheduleRuleError):
            require_pacific_weekend(fri_2355, "effective_from_utc")
        with self.assertRaises(ScheduleRuleError):
            require_pacific_weekend(mon_0000)

    def test_dst_spring_forward_and_fall_back_sundays(self) -> None:
        spring_before = _pt_epoch(2026, 3, 8, 1, 55)
        spring_after = _pt_epoch(2026, 3, 8, 3, 0)
        self.assertEqual(spring_after - spring_before, INTERVAL_SECONDS)
        self.assertTrue(is_pacific_weekend(spring_before))
        self.assertTrue(is_pacific_weekend(spring_after))
        self.assertFalse(is_pacific_weekend(_pt_epoch(2026, 3, 9, 0, 0)))

        fall_pdt = _pt_epoch(2026, 11, 1, 1, 30, fold=0)
        fall_pst = _pt_epoch(2026, 11, 1, 1, 30, fold=1)
        self.assertEqual(fall_pst - fall_pdt, 3600)
        self.assertTrue(is_pacific_weekend(fall_pdt))
        self.assertTrue(is_pacific_weekend(fall_pst))
        self.assertFalse(is_pacific_weekend(_pt_epoch(2026, 11, 2, 0, 0)))

    def test_previous_pacific_saturday_utc_across_all_weekdays_and_dst(self) -> None:
        sat_expected = _pt_epoch(2026, 12, 5, 0, 0)
        for day_offset in range(7):
            dt = datetime(2026, 12, 5, 13, 37, 0, tzinfo=_PT) + timedelta(days=day_offset)
            ts = int(dt.timestamp())
            result = previous_pacific_saturday_utc(ts)
            self.assertEqual(result, sat_expected)
            self.assertEqual(result % INTERVAL_SECONDS, 0)
            self.assertLessEqual(result, ts)
            self.assertTrue(is_pacific_weekend(result))

        self.assertEqual(previous_pacific_saturday_utc(sat_expected), sat_expected)
        self.assertEqual(
            previous_pacific_saturday_utc(_pt_epoch(2026, 11, 1, 1, 30, fold=1)),
            _pt_epoch(2026, 10, 31, 0, 0),
        )
        with self.assertRaises(ValueError):
            previous_pacific_saturday_utc(0)

    def test_format_pacific_iso_and_invalid_timestamp_rejection(self) -> None:
        self.assertEqual(format_pacific_iso(_pt_epoch(2026, 11, 7, 0, 0)), "2026-11-07T00:00:00-08:00")
        self.assertEqual(format_pacific_iso(_pt_epoch(2026, 7, 4, 0, 0)), "2026-07-04T00:00:00-07:00")
        with self.assertRaises(ValueError):
            is_pacific_weekend(_pt_epoch(2026, 12, 5, 0, 0) + 1)
        with self.assertRaises(ValueError):
            require_pacific_weekend(True)
        with self.assertRaises(ValueError):
            format_pacific_iso(-1)


if __name__ == "__main__":
    unittest.main()
