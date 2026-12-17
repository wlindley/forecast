from __future__ import annotations

import math
import unittest

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._tail_math import (
    DEFAULT_GPD_XI_MAX,
    compute_smoothed_tod_sigma,
    shrink_gpd_shape,
    weighted_effective_sample_size,
    weighted_linear_quantile,
)
from forecasting.baselines.fixed_kalman_seasonal import (
    FixedKalmanSeasonalForecaster,
    _pwm_gpd_upper_quantile,
)
from forecasting.baselines.fourier_harmonic import (
    FourierHarmonicForecaster,
    _weighted_tail_quantile,
)
from forecasting.baselines.knn_trajectory_analog import (
    KnnTrajectoryAnalogConfig,
    _predict_delta_quantile,
)
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalForecaster
from forecasting.models import ForecastContext, ForecastRequest, HistoryPoint, SeriesHistory, SeriesRef

_T0_UTC = 1_764_547_200


def _heteroscedastic_series(days: int) -> tuple[HistoryPoint, ...]:
    rng = np.random.default_rng(208)
    n_steps = days * 288
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        tod = i % 288
        hour = tod // 12
        base = 200.0 + 40.0 * math.sin(2.0 * math.pi * tod / 288.0)
        sigma = 15.0 if 6 <= hour <= 10 else 0.5
        pts.append(HistoryPoint(_T0_UTC + i * INTERVAL_SECONDS, base + float(rng.normal(0.0, sigma)), 10))
    return tuple(pts)


def _ctx_at(pts: tuple[HistoryPoint, ...], end_idx: int) -> ForecastContext:
    ref = SeriesRef("heatpump", "fleet_total")
    sliced = pts[: end_idx + 1]
    as_of = sliced[-1].timestamp_utc
    return ForecastContext(ref, as_of, "UTC", SeriesHistory(ref, sliced[0].timestamp_utc, as_of, sliced))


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

    def test_compute_smoothed_tod_sigma_tracks_heteroscedasticity_and_edge_cases(self) -> None:
        empty_sig, empty_g = compute_smoothed_tod_sigma(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp), stride_steps=6)
        self.assertEqual((empty_sig.shape, empty_g), ((288,), 0.0))
        flat_sig, flat_g = compute_smoothed_tod_sigma(np.zeros(48, dtype=np.float64), np.arange(48, dtype=np.intp) * 6, stride_steps=6)
        self.assertEqual((flat_sig.shape, flat_g), ((288,), 0.0))

        rng = np.random.default_rng(77)
        tods = np.tile(np.arange(0, 288, 6, dtype=np.intp), 20)
        scales = np.where((tods >= 72) & (tods < 120), 12.0, 0.5)
        errs = rng.normal(0.0, scales)
        sigma_tod, sigma_g = compute_smoothed_tod_sigma(errs, tods, stride_steps=6)
        self.assertGreater(sigma_g, 0.0)
        self.assertGreater(float(sigma_tod[96]), float(sigma_tod[36]) * 4.0)

    def test_tod_heteroscedastic_models_give_tighter_overnight_margins(self) -> None:
        pts = _heteroscedastic_series(30)
        quiet_idx = 29 * 288 + 2 * 12
        ramp_idx = 29 * 288 + 7 * 12
        ctx_quiet = _ctx_at(pts, quiet_idx)
        ctx_ramp = _ctx_at(pts, ramp_idx)
        req_q99_quiet = ForecastRequest(ctx_quiet.as_of_utc, 3600, 0.99)
        req_q50_quiet = ForecastRequest(ctx_quiet.as_of_utc, 3600, 0.50)
        req_q99_ramp = ForecastRequest(ctx_ramp.as_of_utc, 3600, 0.99)
        req_q50_ramp = ForecastRequest(ctx_ramp.as_of_utc, 3600, 0.50)

        for model in (
            FixedKalmanSeasonalForecaster(),
            FourierHarmonicForecaster(),
            RampBlendedSeasonalForecaster(),
        ):
            with self.subTest(model=model.spec.name):
                q99_q = model.predict(ctx_quiet, req_q99_quiet)
                q50_q = model.predict(ctx_quiet, req_q50_quiet)
                q99_r = model.predict(ctx_ramp, req_q99_ramp)
                q50_r = model.predict(ctx_ramp, req_q50_ramp)
                assert q99_q is not None and q50_q is not None and q99_r is not None and q50_r is not None
                margin_quiet = q99_q.predicted_kw - q50_q.predicted_kw
                margin_ramp = q99_r.predicted_kw - q50_r.predicted_kw
                self.assertGreater(margin_quiet, 0.0)
                self.assertGreater(margin_ramp, margin_quiet * 2.5)


if __name__ == "__main__":
    unittest.main()
