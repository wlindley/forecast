"""Boundary tests for `backtesting.splitter` (`BacktestFold` and `build_folds`)."""
from __future__ import annotations

import unittest
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from backtesting.specs import PACIFIC_TZ_NAME, CalendarFilter, HistorySubset, WalkForwardPolicy
from backtesting.splitter import BacktestFold, build_folds

PACIFIC = ZoneInfo(PACIFIC_TZ_NAME)
HOUR = 3600
DAY = 86_400


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp())


class BacktestFoldValidationTest(unittest.TestCase):
    def test_valid_fold_properties_and_invariants(self) -> None:
        t0 = _utc(2025, 1, 1)
        fold = BacktestFold(
            fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 3300,
            eval_start_utc=t0 + 6900, eval_end_utc=t0 + 7800,
            origin_timestamps_utc=(t0 + 6900, t0 + 7500),
        )
        self.assertEqual(fold.embargo_seconds, 3600)
        self.assertEqual(fold.train_window_seconds, 3600)
        self.assertEqual(fold.origin_count, 2)
        self.assertEqual(fold.first_eval_origin_utc, t0 + 6900)
        self.assertEqual(fold.last_eval_origin_utc, t0 + 7500)

        for bad in (
            dict(fold_index=-1, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 600,)),
            dict(fold_index=True, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 600,)),
            dict(fold_index=0, train_start_utc=t0 + 600, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 900, eval_end_utc=t0 + 1200, origin_timestamps_utc=(t0 + 900,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 300, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 300,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 900, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 900,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=()),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 1200, origin_timestamps_utc=(t0 + 900, t0 + 600)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 1200, origin_timestamps_utc=(t0 + 600, t0 + 600)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 300,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 900,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=(t0 + 601,)),
            dict(fold_index=0, train_start_utc=t0, train_as_of_utc=t0 + 300, eval_start_utc=t0 + 600, eval_end_utc=t0 + 900, origin_timestamps_utc=[t0 + 600]),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    BacktestFold(**bad)  # type: ignore[arg-type]


class WalkForwardSplitterTest(unittest.TestCase):
    def test_expanding_and_sliding_periodic_refits_and_single_fold(self) -> None:
        t0 = _utc(2025, 1, 1)
        subset = HistorySubset(t0, t0 + 8 * HOUR)

        single = build_folds(subset, WalkForwardPolicy("expanding", initial_train_seconds=2 * HOUR), horizon_seconds=HOUR)
        self.assertEqual(len(single), 1)
        f0 = single[0]
        self.assertEqual((f0.train_start_utc, f0.train_as_of_utc), (t0, t0 + 2 * HOUR - 300))
        self.assertEqual((f0.eval_start_utc, f0.eval_end_utc), (t0 + 3 * HOUR - 300, t0 + 7 * HOUR))
        self.assertEqual(f0.embargo_seconds, HOUR)
        self.assertEqual(f0.last_eval_origin_utc + HOUR, t0 + 8 * HOUR - 300)

        exp_policy = WalkForwardPolicy(
            "expanding", initial_train_seconds=2 * HOUR, refit_cadence_seconds=2 * HOUR, origin_stride_seconds=1800
        )
        exp_folds = build_folds(subset, exp_policy, horizon_seconds=HOUR)
        self.assertEqual(len(exp_folds), 3)
        self.assertEqual([f.fold_index for f in exp_folds], [0, 1, 2])
        self.assertTrue(all(f.train_start_utc == t0 for f in exp_folds))
        self.assertEqual([f.train_window_seconds for f in exp_folds], [2 * HOUR, 4 * HOUR, 6 * HOUR])

        slide_policy = WalkForwardPolicy(
            "sliding", initial_train_seconds=2 * HOUR, refit_cadence_seconds=2 * HOUR, origin_stride_seconds=1800
        )
        slide_folds = build_folds(subset, slide_policy, horizon_seconds=HOUR)
        self.assertEqual(len(slide_folds), 3)
        self.assertTrue(all(f.train_window_seconds == 2 * HOUR for f in slide_folds))
        self.assertEqual([f.train_start_utc for f in slide_folds], [t0, t0 + 2 * HOUR, t0 + 4 * HOUR])
        all_origins = [ts for f in slide_folds for ts in f.origin_timestamps_utc]
        self.assertEqual(all_origins, sorted(set(all_origins)))
        self.assertTrue(all(b - a == 1800 for a, b in zip(all_origins, all_origins[1:])))

    def test_explicit_embargo_nondivisible_stride_and_min_subset_boundary(self) -> None:
        t0 = _utc(2025, 1, 1)
        exact_min = HistorySubset(t0, t0 + 3 * HOUR)
        wf_min = WalkForwardPolicy("expanding", initial_train_seconds=HOUR, embargo_seconds=HOUR)
        folds_min = build_folds(exact_min, wf_min, horizon_seconds=HOUR)
        self.assertEqual(len(folds_min), 1)
        self.assertEqual(folds_min[0].origin_timestamps_utc, (t0 + 2 * HOUR - 300,))

        too_short = HistorySubset(t0, t0 + 3 * HOUR - 300)
        with self.assertRaises(ValueError):
            build_folds(too_short, wf_min, horizon_seconds=HOUR)

        # Explicit embargo > horizon and non-divisible stride (cadence=900, stride=600).
        wf_big_emb = WalkForwardPolicy(
            "sliding", initial_train_seconds=HOUR, refit_cadence_seconds=900, origin_stride_seconds=600, embargo_seconds=2 * HOUR
        )
        sub = HistorySubset(t0, t0 + 5 * HOUR)
        folds = build_folds(sub, wf_big_emb, horizon_seconds=HOUR)
        for fold in folds:
            self.assertEqual(fold.embargo_seconds, 2 * HOUR)
            self.assertGreaterEqual(fold.first_eval_origin_utc, fold.train_as_of_utc + 2 * HOUR)
            self.assertLess(fold.last_eval_origin_utc + HOUR, sub.end_utc)
        flat = [ts for f in folds for ts in f.origin_timestamps_utc]
        self.assertTrue(all(b - a == 600 for a, b in zip(flat, flat[1:])))

        with self.assertRaises(ValueError):
            build_folds(sub, WalkForwardPolicy("expanding", initial_train_seconds=HOUR, embargo_seconds=1800), horizon_seconds=HOUR)

    def test_pacific_calendar_filter_across_winter_summer_and_dst_transitions(self) -> None:
        # Winter PST (UTC-8) vs Summer PDT (UTC-7) weekday/month/hour check.
        # 2025-01-15 is Wednesday (weekday=2); 17:00 PST = 2025-01-16T01:00Z.
        win_sub = HistorySubset(
            _utc(2025, 1, 14),
            _utc(2025, 1, 17),
            calendar_filter=CalendarFilter(months=(1,), weekdays=(2,), pacific_hours=(17,)),
        )
        win_folds = build_folds(win_sub, WalkForwardPolicy("expanding", initial_train_seconds=DAY), horizon_seconds=HOUR)
        self.assertEqual(len(win_folds), 1)
        self.assertEqual(win_folds[0].origin_count, 12)
        self.assertEqual(win_folds[0].first_eval_origin_utc, _utc(2025, 1, 16, 1, 0))

        # 2025-07-15 is Tuesday (weekday=1); 17:00 PDT = 2025-07-16T00:00Z.
        sum_sub = HistorySubset(
            _utc(2025, 7, 14),
            _utc(2025, 7, 17),
            calendar_filter=CalendarFilter(months=(7,), weekdays=(1,), pacific_hours=(17,)),
        )
        sum_folds = build_folds(sum_sub, WalkForwardPolicy("expanding", initial_train_seconds=DAY), horizon_seconds=HOUR)
        self.assertEqual(sum_folds[0].origin_count, 12)
        self.assertEqual(sum_folds[0].first_eval_origin_utc, _utc(2025, 7, 16, 0, 0))

        # DST spring-forward: 2025-03-09 skips local 02:00-02:55 (only 23h = 276 slots).
        spring_sub = HistorySubset(
            _utc(2025, 3, 7),
            _utc(2025, 3, 11),
            calendar_filter=CalendarFilter(pacific_hours=(2,)),
        )
        spring_folds = build_folds(spring_sub, WalkForwardPolicy("expanding", initial_train_seconds=DAY), horizon_seconds=HOUR)
        spring_dates = {datetime.fromtimestamp(ts, tz=PACIFIC).date() for ts in spring_folds[0].origin_timestamps_utc}
        self.assertNotIn(date(2025, 3, 9), spring_dates)
        self.assertIn(date(2025, 3, 10), spring_dates)

        # DST fall-back: 2025-11-02 repeats local 01:00-01:55 (24 distinct 5m UTC slots!).
        fall_sub = HistorySubset(
            _utc(2025, 11, 1),
            _utc(2025, 11, 4),
            calendar_filter=CalendarFilter(weekdays=(6,), pacific_hours=(1,)),  # Sunday Nov 2
        )
        fall_folds = build_folds(fall_sub, WalkForwardPolicy("expanding", initial_train_seconds=DAY), horizon_seconds=HOUR)
        self.assertEqual(fall_folds[0].origin_count, 24)
        self.assertEqual(fall_folds[0].first_eval_origin_utc, _utc(2025, 11, 2, 8, 0))
        self.assertEqual(fall_folds[0].last_eval_origin_utc, _utc(2025, 11, 2, 9, 55))

    def test_top_peak_days_empty_fold_skipping_and_error_guards(self) -> None:
        # 5-day span with daily refit; peak day only on day 4 -> earlier folds skipped, fold_index re-indexed to 0.
        sub = HistorySubset(
            _utc(2025, 8, 1),
            _utc(2025, 8, 7),
            calendar_filter=CalendarFilter(pacific_hours=(18,), top_peak_days=2),
        )
        wf = WalkForwardPolicy("expanding", initial_train_seconds=DAY, refit_cadence_seconds=DAY)
        peaks = frozenset({date(2025, 8, 5)})
        folds = build_folds(sub, wf, horizon_seconds=HOUR, peak_day_dates_pacific=peaks)
        self.assertEqual(len(folds), 1)
        self.assertEqual(folds[0].fold_index, 0)
        self.assertEqual(folds[0].origin_count, 12)
        self.assertTrue(all(datetime.fromtimestamp(ts, tz=PACIFIC).date() == date(2025, 8, 5) for ts in folds[0].origin_timestamps_utc))

        # Missing peak_day_dates_pacific when top_peak_days is set.
        with self.assertRaises(ValueError):
            build_folds(sub, wf, horizon_seconds=HOUR)
        # Too many peak dates supplied (> top_peak_days).
        with self.assertRaises(ValueError):
            build_folds(sub, wf, horizon_seconds=HOUR, peak_day_dates_pacific=frozenset({date(2025, 8, 3), date(2025, 8, 4), date(2025, 8, 5)}))
        # datetime instead of date inside peak_day_dates_pacific.
        with self.assertRaises(ValueError):
            build_folds(sub, wf, horizon_seconds=HOUR, peak_day_dates_pacific=frozenset({datetime(2025, 8, 5, tzinfo=timezone.utc)}))
        # Peak dates passed when top_peak_days is None.
        plain_sub = HistorySubset(_utc(2025, 8, 1), _utc(2025, 8, 5))
        with self.assertRaises(ValueError):
            build_folds(plain_sub, wf, horizon_seconds=HOUR, peak_day_dates_pacific=peaks)
        # Calendar filter matching zero origins.
        empty_match = HistorySubset(_utc(2025, 8, 1), _utc(2025, 8, 5), calendar_filter=CalendarFilter(months=(1,)))
        with self.assertRaises(ValueError):
            build_folds(empty_match, wf, horizon_seconds=HOUR)
        # Invalid argument types.
        with self.assertRaises(TypeError):
            build_folds("bad", wf, horizon_seconds=HOUR)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_folds(plain_sub, "bad", horizon_seconds=HOUR)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
