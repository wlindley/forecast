from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import time
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.fixed_kalman_seasonal import (
    FIXED_KALMAN_SEASONAL_FORMAT_VERSION,
    FIXED_KALMAN_SEASONAL_MODEL_NAME,
    FIXED_KALMAN_SEASONAL_MODEL_VERSION,
    FixedKalmanSeasonalCodec,
    FixedKalmanSeasonalConfig,
    FixedKalmanSeasonalForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.models import (
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
SERIES = SeriesRef("heatpump", "fleet_total")


def _local_diurnal(ts: int, tz: ZoneInfo) -> float:
    dt = datetime.fromtimestamp(ts, tz=tz)
    tod = (dt.hour * 3600 + dt.minute * 60 + dt.second) / 86_400.0
    weekend_shift = -10.0 if dt.weekday() >= 5 else 0.0
    return 100.0 + weekend_shift + 28.0 * math.sin(2.0 * math.pi * tod)


def _make_context(
    points: tuple[HistoryPoint, ...],
    *,
    start_utc: int,
    as_of_utc: int,
    tz: str = "UTC",
    series: SeriesRef = SERIES,
) -> ForecastContext:
    return ForecastContext(series, as_of_utc, tz, SeriesHistory(series, start_utc, as_of_utc, points))


def _naive_kalman_final(
    residuals: list[float],
    *,
    phi: float,
    level_snr: float,
    slope_snr: float,
    h_steps: int,
) -> tuple[float, float]:
    i0 = next(i for i, v in enumerate(residuals) if math.isfinite(v))
    l_val, b_val = residuals[i0], 0.0
    phi2 = phi * phi
    p00, p01, p11 = 1.0, 0.0, slope_snr / (1.0 - phi2) if phi < 1.0 else slope_snr
    for val in residuals[i0 + 1 :]:
        lp = l_val + phi * b_val
        bp = phi * b_val
        p00_p = p00 + 2.0 * phi * p01 + phi2 * p11 + level_snr
        p01_p = phi * (p01 + phi * p11)
        p11_p = phi2 * p11 + slope_snr
        if math.isfinite(val):
            s_t = p00_p + 1.0
            k0, k1 = p00_p / s_t, p01_p / s_t
            err = val - lp
            l_val, b_val = lp + k0 * err, bp + k1 * err
            p00, p01 = p00_p / s_t, p01_p / s_t
            p11 = max(0.0, p11_p - k1 * p01_p)
        else:
            l_val, b_val, p00, p01, p11 = lp, bp, p00_p, p01_p, p11_p
    a_h = float(h_steps) if phi == 1.0 else phi * (1.0 - phi**h_steps) / (1.0 - phi)
    sum_aj2 = sum((phi * (1.0 - phi**j) / (1.0 - phi)) ** 2 for j in range(1, h_steps))
    p_norm = p00 + 2.0 * a_h * p01 + a_h * a_h * p11 + h_steps * level_snr + slope_snr * sum_aj2 + 1.0
    return l_val + a_h * b_val, p_norm


class FixedKalmanSeasonalBehaviorTest(unittest.TestCase):
    def test_outage_gap_widens_predictive_variance_monotonically(self) -> None:
        rng = np.random.default_rng(11)
        tz = ZoneInfo("UTC")
        n_steps = 14 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        base_loads = [_local_diurnal(T0 + i * INTERVAL_SECONDS, tz) + float(rng.normal(0.0, 2.5)) for i in range(n_steps)]
        model = FixedKalmanSeasonalForecaster(lookback_seconds=14 * 86_400, max_staleness_seconds=14_400)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)

        stds: list[float] = []
        margins: list[float] = []
        for gap_steps in (0, 6, 12, 24, 36):
            pts = tuple(
                HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i >= n_steps - gap_steps else base_loads[i], 0 if i >= n_steps - gap_steps else 1)
                for i in range(n_steps)
            )
            fc = model.predict(_make_context(pts, start_utc=T0, as_of_utc=origin), req)
            assert fc is not None
            stds.append(float(fc.metadata_dict["predictive_std_kw"]))
            mean_est = float(fc.metadata_dict["seasonal_kw"]) + float(fc.metadata_dict["kalman_residual_kw"])
            margins.append(fc.predicted_kw - mean_est)
            self.assertEqual(fc.metadata_dict["staleness_seconds"], str(gap_steps * INTERVAL_SECONDS))

        for earlier, later in zip(stds, stds[1:]):
            self.assertGreater(later, earlier)
        for earlier, later in zip(margins, margins[1:]):
            self.assertGreater(later, earlier)
        self.assertGreater(stds[-1], stds[0] * 1.5)

    def test_block_scan_matches_naive_kalman_with_outages(self) -> None:
        rng = np.random.default_rng(7)
        n_steps = 10 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        raw = [float(rng.normal(0.0, 3.0)) for _ in range(n_steps)]
        for gap_start in (300, 900, 1800, 2500):
            for k in range(gap_start, gap_start + 15):
                raw[k] = math.nan
        raw[-5:] = [math.nan] * 5
        pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if math.isnan(raw[i]) else 100.0 + raw[i], 0 if math.isnan(raw[i]) else 1)
            for i in range(n_steps)
        )
        model = FixedKalmanSeasonalForecaster(lookback_seconds=10 * 86_400, phi=0.90, level_snr=0.25, slope_snr=0.02)
        fc = model.predict(_make_context(pts, start_utc=T0, as_of_utc=origin), ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        seas_const = float(fc.metadata_dict["seasonal_kw"])
        sigma_obs = float(fc.metadata_dict["sigma_obs_kw"])
        pred_std = float(fc.metadata_dict["predictive_std_kw"])
        self.assertGreater(sigma_obs, 0.0)
        self.assertGreater(pred_std, sigma_obs)
        self.assertTrue(math.isfinite(seas_const))

        flat_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if math.isnan(raw[i]) else raw[i], 0 if math.isnan(raw[i]) else 1)
            for i in range(288)
        )
        fc_1d = model.predict(_make_context(flat_pts, start_utc=T0, as_of_utc=T0 + 287 * INTERVAL_SECONDS), ForecastRequest(origin_utc=T0 + 287 * INTERVAL_SECONDS, horizon_seconds=3600, target_quantile=0.999))
        assert fc_1d is not None
        med_1d = float(np.nanmedian([v for v in raw[:288]]))
        res_1d = [math.nan if math.isnan(v) else v - med_1d for v in raw[:288]]
        exp_rhat, exp_pnorm = _naive_kalman_final(res_1d, phi=0.90, level_snr=0.25, slope_snr=0.02, h_steps=12)
        self.assertAlmostEqual(float(fc_1d.metadata_dict["kalman_residual_kw"]), exp_rhat, places=5)
        self.assertAlmostEqual(
            float(fc_1d.metadata_dict["predictive_std_kw"]),
            float(fc_1d.metadata_dict["sigma_obs_kw"]) * math.sqrt(exp_pnorm),
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
