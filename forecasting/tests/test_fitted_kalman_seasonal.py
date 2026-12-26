from __future__ import annotations

import math
import unittest

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.models import (
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.trainable.fitted_kalman_seasonal import (
    FITTED_KALMAN_MODEL_NAME,
    FittedKalmanSeasonalTrainable,
)

_T0 = 1_764_547_200


def _make_context(
    series: SeriesRef,
    n_steps: int,
    *,
    tz_name: str = "UTC",
    entities: int = 20,
    base_kw: float = 200.0,
    amp_kw: float = 30.0,
    seed: int = 7,
) -> ForecastContext:
    rng = np.random.default_rng(seed)
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = _T0 + i * INTERVAL_SECONDS
        val = base_kw + amp_kw * math.sin(2.0 * math.pi * (i % 288) / 288.0) + float(rng.normal(0.0, 3.0))
        pts.append(HistoryPoint(timestamp_utc=ts, load_kw=val, active_entities=entities))
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone=tz_name, target=hist)


class FittedKalmanSeasonalTest(unittest.TestCase):
    def test_registry_discovery_and_artifact_roundtrip(self) -> None:
        reg = default_registry((FITTED_KALMAN_MODEL_NAME,))
        self.assertIn(FITTED_KALMAN_MODEL_NAME, reg.trainable_names)
        trainer = reg.create_trainable(
            FITTED_KALMAN_MODEL_NAME,
            {"train_lookback_seconds": 5 * 86_400, "predict_lookback_seconds": 5 * 86_400},
        )
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 5, entities=25)
        fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("kalman-1", (hp,), ctx.as_of_utc, 3600, 0.999, ctx.as_of_utc)
        store.save(fitted, prov)
        reloaded = store.load("kalman-1").forecaster
        req50 = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.50)
        req999 = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        f50 = reloaded.predict(ctx, req50)
        f999 = reloaded.predict(ctx, req999)
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertAlmostEqual(f999.predicted_kw, fitted.predict(ctx, req999).predicted_kw)  # type: ignore[union-attr]

    def test_joint_fit_multi_horizon_and_cold_start_fallback(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        nz = SeriesRef("nz_emi", "total", key="NZ")
        ctx_hp = _make_context(hp, 288 * 4, entities=10, base_kw=150.0, seed=1)
        ctx_nz = _make_context(nz, 288 * 4, tz_name="Pacific/Auckland", entities=1, base_kw=4000.0, seed=2)
        trainer = FittedKalmanSeasonalTrainable(train_lookback_seconds=4 * 86_400, predict_lookback_seconds=4 * 86_400)
        fitted = trainer.fit((ctx_hp, ctx_nz), horizon_seconds=7 * 86_400, target_quantile=0.999)
        fc_w = fitted.predict(ctx_nz, ForecastRequest(ctx_nz.as_of_utc, 7 * 86_400, 0.999))
        fc_m = fitted.predict(ctx_nz, ForecastRequest(ctx_nz.as_of_utc, 30 * 86_400, 0.999))
        assert fc_w is not None and fc_m is not None
        self.assertTrue(math.isfinite(fc_w.predicted_kw) and math.isfinite(fc_m.predicted_kw))

        short_ctx = _make_context(hp, 24, entities=1, base_kw=150.0, seed=3)
        cold = trainer.fit((short_ctx,), horizon_seconds=3600, target_quantile=0.999)
        fc_cold = cold.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc, 3600, 0.999))
        assert fc_cold is not None
        self.assertIn(("cold_start", "true"), fc_cold.metadata)


if __name__ == "__main__":
    unittest.main()
