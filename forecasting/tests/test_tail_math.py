from __future__ import annotations

import unittest

import numpy as np

from forecasting.baselines._tail_math import (
    DEFAULT_GPD_XI_MAX,
    shrink_gpd_shape,
    weighted_effective_sample_size,
    weighted_linear_quantile,
)
from forecasting.baselines.fixed_kalman_seasonal import _pwm_gpd_upper_quantile
from forecasting.baselines.fourier_harmonic import _weighted_tail_quantile
from forecasting.baselines.knn_trajectory_analog import (
    KnnTrajectoryAnalogConfig,
    _predict_delta_quantile,
)


class TailMathTest(unittest.TestCase):
    def test_weighted_linear_quantile_avoids_outlier_max_saturation(self) -> None:
        vals = np.concatenate((np.linspace(0.0, 10.0, 49), np.array([500.0])))
        weights = np.ones(vals.size, dtype=np.float64)
        q99 = weighted_linear_quantile(vals, weights, 0.99)
        self.assertEqual(weighted_effective_sample_size(weights), 50.0)
        self.assertLess(q99, 500.0)
        self.assertGreater(q99, 10.0)
        self.assertAlmostEqual(weighted_linear_quantile(np.array([10.0, 20.0]), np.array([1.0, 1.0]), 0.5), 15.0)
        self.assertAlmostEqual(weighted_linear_quantile(np.array([7.0]), np.array([1.0]), 0.99), 7.0)
        self.assertEqual(weighted_effective_sample_size(np.zeros(3, dtype=np.float64)), 0.0)

    def test_shrink_gpd_shape_shrinks_toward_zero_and_clamps(self) -> None:
        self.assertAlmostEqual(shrink_gpd_shape(0.20, 20, -0.25, DEFAULT_GPD_XI_MAX), 0.10, places=9)
        self.assertEqual(shrink_gpd_shape(0.90, 100, -0.25, DEFAULT_GPD_XI_MAX), DEFAULT_GPD_XI_MAX)
        self.assertEqual(shrink_gpd_shape(float("-inf"), 20, -0.25, DEFAULT_GPD_XI_MAX), -0.25)
        self.assertEqual(shrink_gpd_shape(float("inf"), 20, -0.25, DEFAULT_GPD_XI_MAX), DEFAULT_GPD_XI_MAX)

    def test_parametric_tails_do_not_ratchet_above_empirical_spike(self) -> None:
        body = np.linspace(-1.0, 1.0, 180, dtype=np.float64)
        tail_small = np.linspace(1.05, 1.45, 17, dtype=np.float64)
        spikes = np.array([6.0, 6.0, 6.0], dtype=np.float64)
        sample = np.concatenate((body, tail_small, spikes))
        emp_99 = float(np.quantile(sample, 0.99))
        self.assertAlmostEqual(emp_99, 6.0, places=6)

        kalman_q = _pwm_gpd_upper_quantile(sample, 0.99, 0.90)
        self.assertLess(kalman_q, emp_99)

        weights = np.ones(sample.size, dtype=np.float64)
        fourier_q, _, mode = _weighted_tail_quantile(sample, weights, 0.99, overlap=1.0, q0=0.90)
        self.assertEqual(mode, "gpd")
        self.assertLess(fourier_q, emp_99)

        w_norm = weights / float(np.sum(weights))
        knn_q, extrap = _predict_delta_quantile(sample, w_norm, 0.99, KnnTrajectoryAnalogConfig())
        self.assertTrue(extrap)
        self.assertLess(knn_q, emp_99)


if __name__ == "__main__":
    unittest.main()
