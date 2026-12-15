import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.nz_emi_common import (
    NZ_SOURCE_ID,
    NZ_TZ,
    Island,
    NzDispatchBatch,
    NzHierarchyRow,
    NzRtdAccumulator,
    ReconciliationType,
    decode_utf8_text,
    parse_optional_float,
    parse_rtd_run_key,
)


class NzEmiCommonTest(unittest.TestCase):
    def test_decode_utf8_text_strips_bom_for_bytes_and_str(self):
        self.assertEqual(decode_utf8_text(b"\xef\xbb\xbfhello"), "hello")
        self.assertEqual(decode_utf8_text("\ufeffhello"), "hello")
        self.assertEqual(decode_utf8_text("plain"), "plain")

    def test_parse_optional_float_handles_csv_json_and_rejects_invalid(self):
        self.assertIsNone(parse_optional_float(None))
        self.assertIsNone(parse_optional_float(""))
        self.assertIsNone(parse_optional_float("   "))
        self.assertEqual(parse_optional_float(" 7.461 "), 7.461)
        self.assertEqual(parse_optional_float(-3.8), -3.8)
        self.assertEqual(parse_optional_float(0), 0.0)
        for bad in (True, False, "not-a-float", ["1.0"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_optional_float(bad)

    def test_accumulator_sums_multi_unit_preserves_zero_and_backfills_missing(self):
        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        t1 = t0 + 300
        acc = NzRtdAccumulator()
        acc.add(t0, " ARI1102 ", load_mw=0.0, gen_mw=20.0, price=None, is_dead=False, is_disconnected=False)
        acc.add(t0, "ARI1102", load_mw=7.461, gen_mw=0.0, price=20.41, is_dead=True, is_disconnected=False)
        acc.add(t0, "ABY0111", load_mw=-3.8, gen_mw=None, price=17.5, is_disconnected=True)
        acc.add(t1, "ABY0111", load_mw=None, gen_mw=None, price=None)

        batch = acc.build(Quality.RECONCILED, expected_timestamps=(t0, t1), trading_date=date(2026, 12, 4))
        self.assertIsInstance(batch, NzDispatchBatch)
        self.assertEqual(batch.trading_date, date(2026, 12, 4))
        self.assertEqual(str(NZ_TZ), "Pacific/Auckland")

        obs_by_key = {(o.timestamp_utc, o.entity_id): o for o in batch.observations}
        self.assertEqual(set(obs_by_key), {(t0, "ABY0111"), (t0, "ARI1102"), (t1, "ABY0111"), (t1, "ARI1102")})
        ari_kw = obs_by_key[(t0, "ARI1102")].load_kw
        aby_kw = obs_by_key[(t0, "ABY0111")].load_kw
        assert ari_kw is not None and aby_kw is not None
        self.assertAlmostEqual(ari_kw, 7461.0)
        self.assertAlmostEqual(aby_kw, -3800.0)
        self.assertTrue(obs_by_key[(t1, "ABY0111")].is_missing)
        self.assertTrue(obs_by_key[(t1, "ARI1102")].is_missing)
        self.assertTrue(all(o.source == NZ_SOURCE_ID and o.quality == Quality.RECONCILED for o in batch.observations))

        cov_map = {(c.timestamp_utc, c.entity_id, c.name): c.value for c in batch.covariates}
        self.assertAlmostEqual(cov_map[(t0, "ARI1102", "generation_kw")], 20000.0)
        self.assertAlmostEqual(cov_map[(t0, "ARI1102", "price_nzd_per_mwh")], 20.41)
        self.assertEqual(cov_map[(t0, "ARI1102", "is_dead")], 1.0)
        self.assertNotIn((t0, "ARI1102", "is_disconnected"), cov_map)
        self.assertEqual(cov_map[(t0, "ABY0111", "is_disconnected")], 1.0)
        self.assertNotIn((t0, "ABY0111", "is_dead"), cov_map)
        self.assertNotIn((t1, "ABY0111", "generation_kw"), cov_map)

    def test_nz_hierarchy_row_rollup_inclusion_and_validation(self):
        gn = NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 1, 1), date(2025, 12, 31))
        en = NzHierarchyRow("EMB0011", "TENC", Island.NI, "Auckland", ReconciliationType.EN, date(2021, 5, 1), embedded_under_poc="OTA2201")
        gg = NzHierarchyRow("TRU2201", "RHUI", Island.UNKNOWN, "Unknown", ReconciliationType.GG, date(2026, 12, 8))
        self.assertEqual((gn.is_embedded, gn.include_in_parent_rollup), (False, True))
        self.assertEqual((en.is_embedded, en.include_in_parent_rollup), (True, False))
        self.assertEqual((gg.island, gg.island.value, gg.include_in_parent_rollup), (Island.UNKNOWN, "Unknown", True))
        self.assertTrue(gn.is_active_on(date(2020, 1, 1)) and not gn.is_active_on(date(2026, 1, 1)))
        with self.assertRaises(ValueError):
            NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2025, 1, 2), date(2025, 1, 1))
        for bad_island in ("", "Unknown", None):
            with self.subTest(bad_island=bad_island), self.assertRaises(ValueError):
                NzHierarchyRow("OTA2201", "VECT", bad_island, "Auckland", ReconciliationType.GN, date(2020, 1, 1))  # type: ignore[arg-type]

    def test_empty_accumulator_and_unaligned_timestamp(self):
        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        empty = NzRtdAccumulator().build(Quality.LIVE, expected_timestamps=(t0,))
        self.assertEqual(empty, NzDispatchBatch((), (), trading_date=None))
        with self.assertRaises(ValueError):
            NzRtdAccumulator().add(t0 + 1, "ARI1102", load_mw=1.0, gen_mw=None, price=None)

    def test_parse_rtd_run_key_ordering_and_missing(self):
        self.assertIsNone(parse_rtd_run_key(None, None))
        self.assertIsNone(parse_rtd_run_key("  ", " "))
        k1 = parse_rtd_run_key("2026-12-10T00:59:00+13:00", "9")
        k2 = parse_rtd_run_key("2026-12-09T11:59:00Z", "10")
        k3 = parse_rtd_run_key("2026-12-09T12:01:28", "1")
        k_case_only = parse_rtd_run_key(None, "42")
        assert k1 is not None and k2 is not None and k3 is not None and k_case_only is not None
        self.assertLess(k_case_only, k1)
        self.assertLess(k1, k2)
        self.assertLess(k2, k3)

    def test_accumulator_keeps_only_latest_run_key_per_interval(self):
        t0 = to_epoch_utc(datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc))
        r1 = parse_rtd_run_key("2026-12-10T00:59:00+13:00", "172")
        r2 = parse_rtd_run_key("2026-12-10T01:01:28+13:00", "173")
        r3 = parse_rtd_run_key("2026-12-10T01:02:25+13:00", "174")
        acc = NzRtdAccumulator()
        acc.add(t0, "HLY2201", load_mw=5.0, gen_mw=1.0, price=10.0, is_dead=True, run_key=r1)
        acc.add(t0, "OLD0111", load_mw=9.0, gen_mw=0.0, price=10.0, run_key=r1)
        acc.add(t0, "HLY2201", load_mw=20.0, gen_mw=0.0, price=25.0, run_key=r3)
        acc.add(t0, "HLY2201", load_mw=2.5, gen_mw=15.0, price=25.0, run_key=r3)
        acc.add(t0, "HLY2201", load_mw=99.0, gen_mw=99.0, price=99.0, is_disconnected=True, run_key=r2)
        acc.add(t0, "HLY2201", load_mw=50.0, gen_mw=0.0, price=50.0, run_key=None)

        batch = acc.build(Quality.RECONCILED, expected_timestamps=(t0,))
        self.assertEqual([(o.entity_id, o.load_kw) for o in batch.observations], [("HLY2201", 22500.0)])
        cov = {(c.entity_id, c.name): c.value for c in batch.covariates}
        self.assertEqual(cov, {("HLY2201", "generation_kw"): 15000.0, ("HLY2201", "price_nzd_per_mwh"): 25.0})
