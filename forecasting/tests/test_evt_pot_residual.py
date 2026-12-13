from __future__ import annotations

from datetime import datetime, timezone
import math
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecasting.baselines._evt_math import (
    GpdFit,
    compute_tod_sigma,
    decluster_exceedances,
    fit_gpd_pwm,
    gpd_quantile,
    local_hours,
    small_sample_tail_quantile,
)

T0 = 1_764_547_200


class EvtMathPrimitivesTest(unittest.TestCase):
    def test_fit_gpd_pwm_recovers_heavy_tail_and_extrapolates_999(self) -> None:
        rng = np.random.default_rng(42)
        beta_true, xi_true, threshold, q_thr = 0.8, 0.3, 1.5, 0.92
        u_rv = rng.uniform(0.0, 1.0, size=2000)
        exceedances = (beta_true / xi_true) * (np.power(1.0 - u_rv, -xi_true) - 1.0)
        fit = fit_gpd_pwm(exceedances, threshold=threshold, xi_bounds=(-0.2, 0.5))
        self.assertFalse(fit.clamped)
        self.assertAlmostEqual(fit.xi, xi_true, delta=0.06)
        self.assertAlmostEqual(fit.beta, beta_true, delta=0.08)
        self.assertEqual(fit.n_exceedances, 2000)
        q_extrap = gpd_quantile(fit, target_quantile=0.999, threshold_quantile=q_thr)
        expected = threshold + (beta_true / xi_true) * (((1.0 - 0.999) / (1.0 - q_thr)) ** (-xi_true) - 1.0)
        self.assertAlmostEqual(q_extrap, expected, delta=1.2)
        self.assertGreater(q_extrap, gpd_quantile(fit, target_quantile=0.98, threshold_quantile=q_thr))

    def test_gpd_quantile_exponential_limit_when_xi_near_zero(self) -> None:
        fit_zero = GpdFit(threshold=2.0, beta=1.25, xi=0.0, raw_xi=0.0, n_exceedances=50, clamped=False)
        fit_tiny = GpdFit(threshold=2.0, beta=1.25, xi=1e-9, raw_xi=1e-9, n_exceedances=50, clamped=False)
        fit_near = GpdFit(threshold=2.0, beta=1.25, xi=2e-6, raw_xi=2e-6, n_exceedances=50, clamped=False)
        expected = 2.0 - 1.25 * math.log((1.0 - 0.999) / (1.0 - 0.92))
        self.assertAlmostEqual(gpd_quantile(fit_zero, 0.999, 0.92), expected, places=9)
        self.assertAlmostEqual(gpd_quantile(fit_tiny, 0.999, 0.92), expected, places=9)
        self.assertAlmostEqual(gpd_quantile(fit_near, 0.999, 0.92), expected, places=4)

    def test_fit_gpd_pwm_clamps_xi_and_preserves_mean(self) -> None:
        heavy = np.array([0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 100.0], dtype=np.float64)
        fit_hi = fit_gpd_pwm(heavy, threshold=1.0, xi_bounds=(-0.2, 0.5))
        self.assertTrue(fit_hi.clamped)
        self.assertEqual(fit_hi.xi, 0.5)
        self.assertAlmostEqual(fit_hi.beta / (1.0 - fit_hi.xi), float(np.mean(heavy)), places=9)

        flat = np.full(12, 0.5, dtype=np.float64)
        fit_lo = fit_gpd_pwm(flat, threshold=1.0, xi_bounds=(-0.2, 0.5))
        self.assertTrue(fit_lo.clamped)
        self.assertEqual(fit_lo.xi, -0.2)
        self.assertAlmostEqual(fit_lo.beta / (1.0 - fit_lo.xi), 0.5, places=9)

        with self.assertRaises(ValueError):
            fit_gpd_pwm(np.array([1.0]), threshold=0.0)
        with self.assertRaises(ValueError):
            fit_gpd_pwm(np.array([0.0, 1.0]), threshold=0.0)

    def test_decluster_exceedances_merges_contiguous_runs(self) -> None:
        ts = np.array([0, 3600, 7200, 10800, 18000, 21600, 36000], dtype=np.int64)
        vals = np.array([0.5, 2.0, 4.5, 3.0, 0.2, 2.5, 5.0], dtype=np.float64)
        declustered = decluster_exceedances(ts, vals, threshold=1.0, cluster_gap_seconds=3600)
        np.testing.assert_allclose(declustered, np.array([3.5, 1.5, 4.0]))
        empty = decluster_exceedances(ts, vals, threshold=10.0, cluster_gap_seconds=3600)
        self.assertEqual(empty.size, 0)

    def test_compute_tod_sigma_floor_and_dst_local_hours(self) -> None:
        tz = ZoneInfo("America/Los_Angeles")
        spring_start = int(datetime(2025, 3, 8, 12, 0, tzinfo=timezone.utc).timestamp())
        ts_dst = spring_start + np.arange(48, dtype=np.int64) * 3600
        hours = local_hours(ts_dst, tz)
        expected = np.array([datetime.fromtimestamp(int(t), tz).hour for t in ts_dst], dtype=np.int16)
        np.testing.assert_array_equal(hours, expected)

        rng = np.random.default_rng(7)
        ts = T0 + np.arange(20 * 24, dtype=np.int64) * 3600
        res = np.array([
            rng.normal(0.0, 10.0 if (i % 24) == 18 else 0.0) for i in range(ts.size)
        ], dtype=np.float64)
        sigma = compute_tod_sigma(ts, res, ZoneInfo("UTC"))
        self.assertEqual(sigma.shape, (24,))
        self.assertTrue(bool(np.all(sigma > 0.0)))
        self.assertGreater(float(sigma[18]), float(sigma[3]) * 2.0)

        zero_sigma = compute_tod_sigma(ts, np.zeros(ts.size, dtype=np.float64), ZoneInfo("UTC"))
        np.testing.assert_allclose(zero_sigma, np.ones(24, dtype=np.float64))

    def test_small_sample_tail_quantile_monotonic_and_constant_safe(self) -> None:
        z = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0], dtype=np.float64)
        q95 = small_sample_tail_quantile(z, threshold=2.0, target_quantile=0.95, threshold_quantile=0.92)
        q999 = small_sample_tail_quantile(z, threshold=2.0, target_quantile=0.999, threshold_quantile=0.92)
        self.assertGreater(q95, 3.0)
        self.assertGreater(q999, q95)
        flat = np.full(10, 1.5, dtype=np.float64)
        self.assertEqual(small_sample_tail_quantile(flat, 1.5, 0.999, 0.92), 1.5)


if __name__ == "__main__":
    unittest.main()
