import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Quality, Source, to_epoch_utc
from forecast_data.sources.nz_emi_common import (
    NZ_TZ,
    NzDispatchBatch,
    NzRtdAccumulator,
    decode_utf8_text,
    parse_optional_float,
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
        # Multi-unit POC: generator unit + load unit at same (ts, poc)
        acc.add(t0, " ARI1102 ", load_mw=0.0, gen_mw=20.0, price=None, is_dead=False, is_disconnected=False)
        acc.add(t0, "ARI1102", load_mw=7.461, gen_mw=0.0, price=20.41, is_dead=True, is_disconnected=False)
        # Signed negative load + disconnected flag
        acc.add(t0, "ABY0111", load_mw=-3.8, gen_mw=None, price=17.5, is_disconnected=True)
        # Missing load (None) stays is_missing=True
        acc.add(t1, "ABY0111", load_mw=None, gen_mw=None, price=None)

        batch = acc.build(Quality.RECONCILED, expected_timestamps=(t0, t1), trading_date=date(2026, 12, 4))
        self.assertIsInstance(batch, NzDispatchBatch)
        self.assertEqual(batch.trading_date, date(2026, 12, 4))
        self.assertEqual(str(NZ_TZ), "Pacific/Auckland")

        obs_by_key = {(o.timestamp_utc, o.entity_id): o for o in batch.observations}
        self.assertEqual(set(obs_by_key), {(t0, "ABY0111"), (t0, "ARI1102"), (t1, "ABY0111"), (t1, "ARI1102")})
        self.assertAlmostEqual(obs_by_key[(t0, "ARI1102")].load_kw, 7461.0)
        self.assertAlmostEqual(obs_by_key[(t0, "ABY0111")].load_kw, -3800.0)
        self.assertTrue(obs_by_key[(t1, "ABY0111")].is_missing)
        self.assertTrue(obs_by_key[(t1, "ARI1102")].is_missing)
        self.assertTrue(all(o.source == Source.NZ_EMI and o.quality == Quality.RECONCILED for o in batch.observations))

        cov_by_key = {(c.timestamp_utc, c.entity_id): c for c in batch.covariates}
        self.assertAlmostEqual(cov_by_key[(t0, "ARI1102")].generation_kw, 20000.0)
        self.assertAlmostEqual(cov_by_key[(t0, "ARI1102")].price_nzd_per_mwh, 20.41)
        self.assertEqual((cov_by_key[(t0, "ARI1102")].is_dead, cov_by_key[(t0, "ARI1102")].is_disconnected), (True, False))
        self.assertEqual((cov_by_key[(t0, "ABY0111")].is_dead, cov_by_key[(t0, "ABY0111")].is_disconnected), (False, True))

    def test_empty_accumulator_and_unaligned_timestamp(self):
        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        empty = NzRtdAccumulator().build(Quality.LIVE, expected_timestamps=(t0,))
        self.assertEqual(empty, NzDispatchBatch((), (), trading_date=None))
        with self.assertRaises(ValueError):
            NzRtdAccumulator().add(t0 + 1, "ARI1102", load_mw=1.0, gen_mw=None, price=None)
