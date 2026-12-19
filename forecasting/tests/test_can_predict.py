from __future__ import annotations

import unittest

from forecasting.baselines._hedge_eval import build_shared_history
from forecasting.baselines.diurnal_ratio import DiurnalRatioForecaster
from forecasting.baselines.evt_pot_residual import EvtPotResidualForecaster, EvtPotResidualWrapper
from forecasting.baselines.knn_trajectory_analog import KnnTrajectoryAnalogConfig, KnnTrajectoryAnalogForecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import PersistenceResidualQuantileForecaster
from forecasting.baselines.pinball_hedge_ensemble import (
    PinballHedgeEnsembleConfig,
    PinballHedgeEnsembleForecaster,
    _select_eval_origins,
)
from forecasting.canonical import HORIZON_1H_SECONDS, HORIZON_1M_SECONDS, HORIZON_1W_SECONDS
from forecasting.models import ForecastContext, HistoryPoint, SeriesHistory, SeriesRef


class StatisticalCanPredictTest(unittest.TestCase):

    def test_persistence_residual_quantile_limits(self) -> None:
        fc = PersistenceResidualQuantileForecaster()
        self.assertEqual(fc.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1W_SECONDS), (True, None))
        ok, reason = fc.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)
        ok_short, _ = fc.can_predict(HORIZON_1W_SECONDS, available_history_seconds=14 * 86_400)
        self.assertFalse(ok_short)
        long_fc = PersistenceResidualQuantileForecaster(lookback_seconds=180 * 86_400)
        self.assertEqual(long_fc.can_predict(HORIZON_1M_SECONDS), (True, None))

    def test_diurnal_ratio_limits(self) -> None:
        fc = DiurnalRatioForecaster()
        self.assertEqual(fc.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1W_SECONDS), (True, None))
        ok, reason = fc.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)
        ok_short, _ = fc.can_predict(HORIZON_1W_SECONDS, available_history_seconds=10 * 86_400)
        self.assertFalse(ok_short)
        long_fc = DiurnalRatioForecaster(lookback_seconds=60 * 86_400)
        self.assertEqual(long_fc.can_predict(HORIZON_1M_SECONDS), (True, None))

    def test_evt_pot_residual_limits_compose_base(self) -> None:
        fc = EvtPotResidualForecaster()
        self.assertEqual(fc.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1W_SECONDS), (True, None))
        ok, reason = fc.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)
        wrapped_pers = EvtPotResidualWrapper(PersistenceForecaster(), lookback_seconds=42 * 86_400)
        self.assertEqual(wrapped_pers.can_predict(HORIZON_1W_SECONDS), (True, None))
        ok_m, _ = wrapped_pers.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok_m)
        long_wrapped = EvtPotResidualWrapper(PersistenceForecaster(), lookback_seconds=60 * 86_400)
        self.assertEqual(long_wrapped.can_predict(HORIZON_1M_SECONDS), (True, None))

    def test_pinball_hedge_ensemble_limits_and_empty_eval_guard(self) -> None:
        fc = PinballHedgeEnsembleForecaster()
        self.assertEqual(fc.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1W_SECONDS), (True, None))
        ok, reason = fc.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok)
        self.assertIsNotNone(reason)
        ok_short, _ = fc.can_predict(HORIZON_1W_SECONDS, available_history_seconds=HORIZON_1W_SECONDS)
        self.assertFalse(ok_short)
        all_reject = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(members=("diurnal_ratio",), eval_window_seconds=45 * 86_400)
        )
        ok_no_member, _ = all_reject.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok_no_member)

        ref = SeriesRef("heatpump", "fleet_total")
        t0 = 1_764_547_200
        pts = tuple(HistoryPoint(t0 + i * 300, 10.0, 1) for i in range(60))
        ctx = ForecastContext(ref, t0 + 59 * 300, "UTC", SeriesHistory(ref, t0, t0 + 59 * 300, pts))
        hist = build_shared_history(ctx)
        assert hist is not None
        idx, origins, actuals = _select_eval_origins(
            hist, PinballHedgeEnsembleConfig(eval_window_seconds=3600, eval_stride_seconds=300), horizon_seconds=7200
        )
        self.assertEqual(idx.size, 0)
        self.assertEqual(origins.size, 0)
        self.assertEqual(actuals.size, 0)

    def test_knn_trajectory_analog_limits(self) -> None:
        fc = KnnTrajectoryAnalogForecaster()
        self.assertEqual(fc.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1W_SECONDS), (True, None))
        self.assertEqual(fc.can_predict(HORIZON_1M_SECONDS), (True, None))
        ok_short, _ = fc.can_predict(HORIZON_1M_SECONDS, available_history_seconds=31 * 86_400)
        self.assertFalse(ok_short)
        short_fc = KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig(lookback_seconds=31 * 86_400))
        ok_cfg, _ = short_fc.can_predict(HORIZON_1M_SECONDS)
        self.assertFalse(ok_cfg)


class TsfmCanPredictTest(unittest.TestCase):

    def test_tsfm_native_horizon_and_history_limits(self) -> None:
        from forecasting.baselines.chronos2 import Chronos2Forecaster
        from forecasting.baselines.flowstate import FlowStateForecaster
        from forecasting.baselines.timestral import TimestralForecaster
        from forecasting.baselines.toto import TotoForecaster

        flowstate = FlowStateForecaster()
        self.assertEqual(flowstate.can_predict(HORIZON_1H_SECONDS), (True, None))
        self.assertEqual(flowstate.can_predict(6 * 3600), (True, None))
        self.assertFalse(flowstate.can_predict(6 * 3600 + 300)[0])
        self.assertFalse(flowstate.can_predict(HORIZON_1W_SECONDS)[0])
        self.assertFalse(flowstate.can_predict(HORIZON_1H_SECONDS, available_history_seconds=300)[0])

        for forecaster in (Chronos2Forecaster(), TimestralForecaster(), TotoForecaster()):
            self.assertEqual(forecaster.can_predict(HORIZON_1H_SECONDS), (True, None))
            self.assertEqual(forecaster.can_predict(24 * 3600), (True, None))
            self.assertFalse(forecaster.can_predict(24 * 3600 + 300)[0])
            self.assertFalse(forecaster.can_predict(HORIZON_1W_SECONDS)[0])
            self.assertFalse(forecaster.can_predict(HORIZON_1M_SECONDS)[0])
            self.assertFalse(forecaster.can_predict(HORIZON_1H_SECONDS, available_history_seconds=300)[0])


if __name__ == "__main__":
    unittest.main()
