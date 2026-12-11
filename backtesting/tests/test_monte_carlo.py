"""Boundary, reproducibility, and statistical-fidelity tests for `backtesting.monte_carlo`."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

import numpy as np

from backtesting.monte_carlo import (
    FittedSeriesDistribution,
    SyntheticSeriesGenerator,
    apply_stress,
)
from backtesting.specs import PACIFIC_TZ_NAME, StressConfig
from forecast_data import INTERVAL_SECONDS
from forecasting import SeriesRef

T0 = int(datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc).timestamp())  # Monday 00:00Z
DAY = 86_400
SERIES = SeriesRef("nz_emi", "network", "VECTOR")


class FittedDistributionValidationTest(unittest.TestCase):
    def test_valid_distribution_and_invalid_boundaries(self) -> None:
        dist = FittedSeriesDistribution(
            series=SERIES,
            timezone=PACIFIC_TZ_NAME,
            generator_name="mstl_block_bootstrap",
            calibration_start_utc=T0,
            calibration_as_of_utc=T0 + DAY - INTERVAL_SECONDS,
            valid_point_count=288,
            state=("opaque",),
        )
        self.assertEqual(dist.calibration_duration_seconds, DAY)

        for bad in (
            dict(series="bad", timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone="Mars/Olympus", generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="Bad-Name", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0 + 1, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0 + 600, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=0, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=True, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=None),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    FittedSeriesDistribution(**bad)  # type: ignore[arg-type]

        self.assertTrue(hasattr(SyntheticSeriesGenerator, "fit"))
        self.assertTrue(hasattr(SyntheticSeriesGenerator, "sample"))


class ApplyStressTest(unittest.TestCase):
    def test_scaling_tail_boost_level_shift_and_missingness_modes(self) -> None:
        rng = np.random.default_rng(11)
        baseline = np.full(2000, 100.0, dtype=np.float64)
        deviations = rng.normal(0.0, 5.0, size=2000)
        values = baseline + deviations

        shifted, mask_none = apply_stress(values, baseline, StressConfig(level_shift_kw=12.5), np.random.default_rng(1))
        self.assertAlmostEqual(float(np.mean(shifted - values)), 12.5, places=6)
        self.assertEqual(int(mask_none.sum()), 0)

        scaled, _ = apply_stress(values, baseline, StressConfig(residual_scale=2.0), np.random.default_rng(1))
        self.assertAlmostEqual(float(np.std(scaled - baseline)), 2.0 * float(np.std(deviations)), places=6)

        boosted, _ = apply_stress(values, baseline, StressConfig(upper_tail_boost=2.5), np.random.default_rng(1))
        self.assertGreater(float(np.quantile(boosted, 0.99)), float(np.quantile(values, 0.99)))
        self.assertGreater(float(np.max(boosted)), float(np.max(values)))
        self.assertTrue(np.allclose(boosted[deviations <= 0.0], values[deviations <= 0.0]))

        _, iid_mask = apply_stress(values, baseline, StressConfig(missingness_rate=0.15, outage_block_steps=0), np.random.default_rng(7))
        self.assertGreater(float(iid_mask.mean()), 0.10)
        self.assertLess(float(iid_mask.mean()), 0.20)

        _, blk_mask = apply_stress(values, baseline, StressConfig(missingness_rate=0.15, outage_block_steps=12), np.random.default_rng(7))
        self.assertGreater(float(blk_mask.mean()), 0.05)
        self.assertLess(float(blk_mask.mean()), 0.30)
        runs = np.diff(np.concatenate(([0], blk_mask.astype(np.int64), [0])))
        lengths = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
        self.assertTrue(lengths.size > 0 and int(np.max(lengths)) >= 12)

        s1, m1 = apply_stress(values, baseline, StressConfig(missingness_rate=0.1, outage_block_steps=6), np.random.default_rng(99))
        s2, m2 = apply_stress(values, baseline, StressConfig(missingness_rate=0.1, outage_block_steps=6), np.random.default_rng(99))
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(m1, m2))

    def test_apply_stress_rejects_invalid_inputs(self) -> None:
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        rng = np.random.default_rng(0)
        for bad_args in (
            (arr, arr, "not-stress", rng),
            (arr, arr, StressConfig(), "not-rng"),
            (arr, np.array([1.0, 2.0]), StressConfig(), rng),
            (arr.reshape(1, 3), arr.reshape(1, 3), StressConfig(), rng),
            (np.array([1.0, float("nan"), 3.0]), arr, StressConfig(), rng),
            (arr, np.array([1.0, float("inf"), 3.0]), StressConfig(), rng),
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(ValueError):
                    apply_stress(*bad_args)


if __name__ == "__main__":
    unittest.main()
