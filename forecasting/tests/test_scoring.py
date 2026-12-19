from __future__ import annotations

import math
import unittest

from forecast_data import INTERVAL_SECONDS
from forecasting.boundaries import IssuedForecastRecord
from forecasting.models import Forecast, SeriesRef
from forecasting.scoring import (
    TRAILING_WINDOWS,
    EvaluatedSlot,
    WindowScoreSummary,
    compute_trailing_windows,
    evaluate_slots,
    pinball_loss,
    summarize_window,
)

_END_UTC = 1_796_889_600


class PinballLossTest(unittest.TestCase):
    def test_exact_999_to_1_asymmetry_exact_hit_and_negative_loads(self) -> None:
        shortfall = pinball_loss(90.0, 100.0)
        excess = pinball_loss(110.0, 100.0)
        self.assertAlmostEqual(shortfall, 9.99, places=12)
        self.assertAlmostEqual(excess, 0.01, places=12)
        self.assertAlmostEqual(shortfall / excess, 999.0, places=9)
        self.assertEqual(pinball_loss(100.0, 100.0), 0.0)
        self.assertAlmostEqual(pinball_loss(-20.0, -10.0), 9.99, places=12)
        self.assertAlmostEqual(pinball_loss(-5.0, -10.0), 0.005, places=12)
        self.assertAlmostEqual(pinball_loss(80.0, 100.0, quantile=0.9), 18.0, places=12)
        self.assertAlmostEqual(pinball_loss(120.0, 100.0, quantile=0.9), 2.0, places=12)

    def test_pinball_loss_rejects_non_finite_bool_and_bad_quantile(self) -> None:
        for pred, act, q in (
            (math.nan, 10.0, 0.999), (10.0, math.inf, 0.999), (True, 10.0, 0.999),
            (10.0, 10.0, 0.0), (10.0, 10.0, 1.0), (10.0, 10.0, math.nan),
        ):
            with self.assertRaises(ValueError):
                pinball_loss(pred, act, quantile=q)


class EvaluateSlotsTest(unittest.TestCase):
    def test_evaluates_issued_records_forecasts_floats_abstentions_and_missing_actuals(self) -> None:
        horizon = 3600
        ts = tuple(_END_UTC - (4 - i) * INTERVAL_SECONDS for i in range(5))
        rec_cov = IssuedForecastRecord("heatpump/fleet_total", ts[0] - horizon, horizon, 0.999, "persistence@1", "persistence", "1", 110.0, ts[0] - horizon)
        fc_exc = Forecast(SeriesRef("heatpump", "fleet_total"), ts[1] - horizon, horizon, 0.999, 90.0, "persistence", "1")
        rec_abs = IssuedForecastRecord("heatpump/fleet_total", ts[2] - horizon, horizon, 0.999, "persistence@1", "persistence", "1", None, ts[2] - horizon)
        slots = evaluate_slots(
            ts,
            actuals_by_ts={ts[0]: 100.0, ts[1]: 100.0, ts[2]: 100.0, ts[3]: 100.0, ts[4]: None},
            forecasts_by_target_ts={ts[0]: rec_cov, ts[1]: fc_exc, ts[2]: rec_abs, ts[3]: 100.0, ts[4]: 120.0},
            horizon_seconds=horizon,
        )
        self.assertTrue(slots[0].covered and not slots[0].is_exceedance)
        self.assertAlmostEqual(slots[0].excess_kw or 0.0, 10.0)
        self.assertEqual(slots[0].shortfall_kw, 0.0)
        self.assertAlmostEqual(slots[0].pinball_kw or 0.0, 0.01)

        self.assertFalse(slots[1].covered)
        self.assertTrue(slots[1].is_exceedance)
        self.assertEqual(slots[1].forecaster_id, "persistence@1")
        self.assertAlmostEqual(slots[1].shortfall_kw or 0.0, 10.0)
        self.assertAlmostEqual(slots[1].pinball_kw or 0.0, 9.99)

        self.assertTrue(slots[2].abstained and not slots[2].evaluated)
        self.assertFalse(slots[2].covered)
        self.assertIsNone(slots[2].pinball_kw)
        self.assertIsNone(slots[2].shortfall_kw)
        self.assertIsNone(slots[2].excess_kw)

        self.assertTrue(slots[3].covered)
        self.assertEqual(slots[3].pinball_kw, 0.0)

        self.assertFalse(slots[4].scored or slots[4].abstained)
        self.assertIsNone(slots[4].covered)
        self.assertIsNone(slots[4].pinball_kw)

    def test_evaluate_slots_validation_and_mismatch_errors(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_slots((_END_UTC, _END_UTC), {}, {})
        with self.assertRaises(ValueError):
            evaluate_slots((300,), {}, {}, horizon_seconds=3600)
        bad_rec = IssuedForecastRecord("heatpump/fleet_total", _END_UTC - 7200, 3600, 0.999, "persistence@1", "persistence", "1", 10.0, 0)
        bad_fc = Forecast(SeriesRef("heatpump", "fleet_total"), _END_UTC - 7200, 3600, 0.999, 10.0, "persistence", "1")
        with self.assertRaises(ValueError):
            evaluate_slots((_END_UTC,), {_END_UTC: 10.0}, {_END_UTC: bad_rec})
        with self.assertRaises(ValueError):
            evaluate_slots((_END_UTC,), {_END_UTC: 10.0}, {_END_UTC: bad_fc})
        with self.assertRaises(TypeError):
            evaluate_slots((_END_UTC,), {_END_UTC: 10.0}, {_END_UTC: "bad"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            EvaluatedSlot(_END_UTC, _END_UTC, 10.0, 10.0)


class WindowScoreSummaryTest(unittest.TestCase):
    def test_trailing_windows_normalization_abstentions_and_missing_actuals(self) -> None:
        self.assertEqual(TRAILING_WINDOWS, (("1h", 3600), ("24h", 86400), ("30d", 30 * 86400)))
        ts_1h = tuple(_END_UTC - (11 - i) * INTERVAL_SECONDS for i in range(12))
        old_ts = _END_UTC - 2 * 86400
        actuals: dict[int, float | None] = {old_ts: 200.0}
        forecasts: dict[int, float | None] = {old_ts: 200.0}
        for idx, t in enumerate(ts_1h):
            if idx < 6:
                actuals[t], forecasts[t] = 100.0, 110.0
            elif idx < 10:
                actuals[t], forecasts[t] = 100.0, 90.0
            elif idx == 10:
                actuals[t], forecasts[t] = 100.0, None
            else:
                actuals[t], forecasts[t] = None, 100.0

        windows = compute_trailing_windows(evaluate_slots((old_ts, *ts_1h), actuals, forecasts), end_utc=_END_UTC)
        w1h = windows["1h"]
        self.assertEqual((w1h.total_slots, w1h.scored_slots, w1h.evaluated_slots, w1h.abstained_slots, w1h.missing_actual_slots), (12, 11, 10, 1, 1))
        self.assertEqual((w1h.covered_slots, w1h.exceedance_count), (6, 4))
        self.assertAlmostEqual(w1h.coverage_pct or 0.0, (6 / 11) * 100.0)
        self.assertAlmostEqual(w1h.abstention_rate_pct or 0.0, (1 / 11) * 100.0)
        self.assertAlmostEqual(w1h.mean_pinball_kw or 0.0, 4.002, places=9)
        self.assertAlmostEqual(w1h.mean_excess_kw or 0.0, 6.0, places=9)
        self.assertAlmostEqual(w1h.max_shortfall_kw or 0.0, 10.0, places=9)
        expected_ref = 1300.0 / 12.0
        self.assertAlmostEqual(w1h.reference_mean_actual_kw or 0.0, expected_ref, places=9)
        self.assertAlmostEqual(w1h.normalized_pinball_pct or 0.0, (4.002 / expected_ref) * 100.0, places=9)
        self.assertAlmostEqual(w1h.mean_excess_pct or 0.0, (6.0 / expected_ref) * 100.0, places=9)
        self.assertEqual(w1h.to_dict()["exceedance_count"], 4)

    def test_empty_window_nonpositive_reference_duplicates_and_summary_invariants(self) -> None:
        empty = summarize_window((), window_key="1h", window_seconds=3600, end_utc=_END_UTC)
        self.assertEqual((empty.total_slots, empty.missing_actual_slots), (12, 12))
        self.assertIsNone(empty.coverage_pct)
        self.assertIsNone(empty.abstention_rate_pct)
        self.assertIsNone(empty.mean_pinball_kw)
        self.assertIsNone(empty.normalized_pinball_pct)

        zero_slot = EvaluatedSlot(_END_UTC, _END_UTC - 3600, 0.0, 5.0)
        w_zero = summarize_window((zero_slot,), window_key="1h", window_seconds=3600, end_utc=_END_UTC, reference_mean_actual_kw=0.0)
        self.assertIsNone(w_zero.normalized_pinball_pct)
        self.assertIsNone(w_zero.mean_excess_pct)

        signed_slots = (
            EvaluatedSlot(_END_UTC - 300, _END_UTC - 3900, -100.0, -90.0),
            EvaluatedSlot(_END_UTC, _END_UTC - 3600, 100.0, 110.0),
        )
        signed_wins = compute_trailing_windows(signed_slots, end_utc=_END_UTC)
        self.assertAlmostEqual(signed_wins["1h"].reference_mean_actual_kw or 0.0, 0.0)
        self.assertAlmostEqual(signed_wins["1h"].reference_mean_abs_actual_kw or 0.0, 100.0)
        self.assertAlmostEqual(signed_wins["1h"].normalized_pinball_pct or 0.0, 0.01, places=9)
        self.assertAlmostEqual(signed_wins["1h"].mean_excess_pct or 0.0, 10.0, places=9)

        with self.assertRaises(ValueError):
            summarize_window((zero_slot, zero_slot), window_key="1h", window_seconds=3600, end_utc=_END_UTC)
        with self.assertRaises(ValueError):
            summarize_window((), window_key="1h", window_seconds=3600, end_utc=300)
        bad_summaries = (
            ("1h", 3600, _END_UTC - 7200, _END_UTC, 0, 0, 0, None, None, None, None),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 1, 0, 2, 0.0, 0.0, 0.0, 10.0),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 0, 0, 0, 1.0, None, None, None),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 0, 0, 0, None, None, None, 10.0),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 1, 0, 1, None, 0.0, 0.0, 10.0),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 1, 0, 1, -0.1, 0.0, 0.0, 10.0),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 1, 0, 1, 0.0, 0.0, 0.0, None),
            ("1h", 3600, _END_UTC - 3600, _END_UTC, 12, 1, 12, 0.0, 0.0, 0.0, 10.0),
        )
        for args in bad_summaries:
            with self.assertRaises(ValueError):
                WindowScoreSummary(*args)


if __name__ == "__main__":
    unittest.main()
