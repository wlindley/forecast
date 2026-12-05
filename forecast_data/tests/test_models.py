import math
import unittest
from datetime import date, datetime, timedelta, timezone

from forecast_data.models import (
    INTERVAL_SECONDS, Entity, HeatpumpCovariate, Island, NzCovariate,
    NzHierarchyRow, Observation, Quality, ReconciliationType, Source,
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
        self.assertEqual(
            tuple(rt.value for rt in ReconciliationType),
            ("GN", "GD", "GG", "EN", "NP"),
        )
        self.assertEqual((Island.NI.value, Island.SI.value), ("NI", "SI"))


class ObservationAndCovariateTest(unittest.TestCase):
    TS = 1767225900  # 2026-01-01T00:05:00Z

    def test_observation_valid_signed_and_missing_and_derived_properties(self):
        obs = Observation(self.TS, Source.NZ_EMI, "ARI1102", -3800.0, False, Quality.RECONCILED)
        self.assertEqual(obs.timestamp_dt, datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc))
        self.assertEqual(obs.year_month, (2026, 1))
        missing = Observation(self.TS, Source.HEATPUMP, "42", None, True, Quality.LIVE)
        self.assertTrue(missing.is_missing)
        self.assertIsNone(missing.load_kw)

    def test_observation_rejects_invalid_states(self):
        bad_cases = [
            (self.TS + 1, Source.NZ_EMI, "ARI1102", 1.0, False, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", 1.0, False, Quality.LIVE),
            (self.TS, Source.NZ_EMI, "  ", 1.0, False, Quality.LIVE),
            (self.TS, Source.NZ_EMI, "ARI1102", None, False, Quality.LIVE),
            (self.TS, Source.NZ_EMI, "ARI1102", 1.0, True, Quality.LIVE),
            (self.TS, Source.NZ_EMI, "ARI1102", math.nan, False, Quality.LIVE),
            (self.TS, Source.NZ_EMI, "ARI1102", 1.0, False, "live"),
        ]
        for args in bad_cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Observation(*args)

    def test_covariates_validate_timestamps_and_finite_fields(self):
        nz = NzCovariate(self.TS, "ARI1102", generation_kw=500.0, price_nzd_per_mwh=85.5)
        hpm = HeatpumpCovariate(self.TS, "42", immersion_kw=0.0, outside_temp_c=-2.5)
        self.assertEqual((nz.year_month, hpm.year_month), ((2026, 1), (2026, 1)))
        with self.assertRaises(ValueError):
            NzCovariate(self.TS, "ARI1102", generation_kw=math.inf)
        with self.assertRaises(ValueError):
            HeatpumpCovariate(self.TS + 5, "42", heat_kw=3.0)
        with self.assertRaises(ValueError):
            HeatpumpCovariate(self.TS, "42", room_temp_c=math.nan)


class EntityAndHierarchyTest(unittest.TestCase):
    def test_entity_valid_and_rejects_inverted_seen_bounds(self):
        ent = Entity(
            Source.HEATPUMP, "42", "Bristol 5kW",
            metadata=(("hp_output", "5"), ("location", "UK")),
            first_seen_utc=600, last_seen_utc=900,
        )
        self.assertEqual(ent.metadata_dict, {"hp_output": "5", "location": "UK"})
        with self.assertRaises(ValueError):
            Entity(Source.HEATPUMP, "42", "Bad", first_seen_utc=900, last_seen_utc=600)
        with self.assertRaises(ValueError):
            Entity(Source.HEATPUMP, "", "Empty id")

    def test_nz_hierarchy_rollup_inclusion_and_effective_dates(self):
        gn = NzHierarchyRow(
            poc="OTA2201", network="VECT", island=Island.NI, region="Auckland",
            reconciliation_type=ReconciliationType.GN,
            start_date=date(2020, 1, 1), end_date=date(2025, 12, 31),
        )
        en = NzHierarchyRow(
            poc="EMB0011", network="TENC", island=Island.NI, region="Auckland",
            reconciliation_type=ReconciliationType.EN,
            embedded_under_poc="OTA2201", start_date=date(2021, 5, 1),
        )
        gd = NzHierarchyRow(
            poc="TWI2201", network="NZAS", island=Island.SI, region="Southland",
            reconciliation_type=ReconciliationType.GD, start_date=date(2020, 1, 1),
        )
        np_row = NzHierarchyRow(
            poc="ANI0331", network="BOPD", island=Island.NI, region="Bay of Plenty",
            reconciliation_type=ReconciliationType.NP,
            embedded_under_poc="MAT1101", start_date=date(2020, 1, 1),
        )
        self.assertEqual((gn.is_embedded, gn.include_in_parent_rollup), (False, True))
        self.assertEqual((gd.is_embedded, gd.include_in_parent_rollup), (False, True))
        self.assertEqual((en.is_embedded, en.include_in_parent_rollup), (True, False))
        self.assertEqual((np_row.is_embedded, np_row.include_in_parent_rollup), (True, False))
        self.assertTrue(gn.is_active_on(date(2020, 1, 1)))
        self.assertFalse(gn.is_active_on(date(2026, 1, 1)))
        self.assertTrue(en.is_active_on(date(2026, 12, 5)))
        self.assertFalse(en.is_active_on(date(2021, 4, 30)))

    def test_nz_hierarchy_rejects_inverted_dates_or_bad_types(self):
        with self.assertRaises(ValueError):
            NzHierarchyRow(
                poc="OTA2201", network="VECT", island=Island.NI, region="Auckland",
                reconciliation_type=ReconciliationType.GN,
                start_date=date(2025, 1, 2), end_date=date(2025, 1, 1),
            )
        with self.assertRaises(ValueError):
            NzHierarchyRow(
                poc="OTA2201", network="VECT", island="NI", region="Auckland",
                reconciliation_type=ReconciliationType.GN, start_date=date(2020, 1, 1),
            )
