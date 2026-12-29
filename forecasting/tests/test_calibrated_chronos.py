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
from forecasting.tests.fakes import FakeChronos2Backend
from forecasting.trainable.calibrated_chronos import (
    CALIBRATED_CHRONOS_MODEL_NAME,
    CalibratedChronosConfig,
    CalibratedChronosTrainable,
)

_T0 = 1_764_547_200


def _make_context(series: SeriesRef, n_steps: int, *, base_kw: float = 300.0, entities: int = 10) -> ForecastContext:
    rng = np.random.default_rng(11)
    pts = [
        HistoryPoint(
            timestamp_utc=_T0 + i * INTERVAL_SECONDS,
            load_kw=base_kw + 25.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0) + float(rng.normal(0.0, 4.0)),
            active_entities=entities,
        )
        for i in range(n_steps)
    ]
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone="UTC", target=hist)


class CalibratedChronosTest(unittest.TestCase):
    def test_fit_predict_1h_1w_1m_with_fake_backend(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 10, entities=10)
        backend = FakeChronos2Backend(spread=5.0)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=10 * 86_400,
            predict_lookback_seconds=10 * 86_400,
            context_steps=64,
            calibration_origins=8,
            min_valid_points=8,
        )
        trainer = CalibratedChronosTrainable(cfg, backend=backend)
        fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
        f50 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.50))
        f999 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.999))
        f1w = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 7 * 86_400, 0.999))
        f1m = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 30 * 86_400, 0.999))
        assert f50 is not None and f999 is not None and f1w is not None and f1m is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertTrue(math.isfinite(f1w.predicted_kw) and math.isfinite(f1m.predicted_kw))
        self.assertGreater(len(backend.requests), 4)

    def test_registry_and_codec_roundtrip_plus_cold_start(self) -> None:
        reg = default_registry((CALIBRATED_CHRONOS_MODEL_NAME,))
        self.assertIn(CALIBRATED_CHRONOS_MODEL_NAME, reg.trainable_names)
        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 20, entities=1)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=86_400, predict_lookback_seconds=86_400,
            context_steps=32, calibration_origins=4, min_valid_points=8,
        )
        fitted = CalibratedChronosTrainable(cfg, backend=FakeChronos2Backend()).fit(
            (short_ctx,), horizon_seconds=3600, target_quantile=0.999
        )
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("chronos-cal-1", (hp,), short_ctx.as_of_utc, 3600, 0.999, short_ctx.as_of_utc)
        store.save(fitted, prov)
        loaded = store.load("chronos-cal-1")
        self.assertEqual(loaded.forecaster.spec.name, CALIBRATED_CHRONOS_MODEL_NAME)

    def test_1w_predict_reuses_aligned_bucket_cache_across_5m_origins(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        full_ctx = _make_context(hp, 288 * 5 + 24, entities=10)
        pts = full_ctx.target.points
        backend = FakeChronos2Backend(spread=5.0)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=5 * 86_400,
            predict_lookback_seconds=5 * 86_400,
            context_steps=64,
            calibration_origins=4,
            min_valid_points=8,
        )
        fitted = CalibratedChronosTrainable(cfg, backend=backend).fit((full_ctx,), horizon_seconds=7 * 86_400)
        backend.requests.clear()
        base_idx = 288 * 5
        for offset in (0, 1, 2, 3):
            sub_pts = pts[: base_idx + offset + 1]
            as_of = sub_pts[-1].timestamp_utc
            ctx = ForecastContext(hp, as_of, "UTC", SeriesHistory(hp, sub_pts[0].timestamp_utc, as_of, sub_pts))
            fc = fitted.predict(ctx, ForecastRequest(as_of, 7 * 86_400, 0.999))
            assert fc is not None and math.isfinite(fc.predicted_kw)
        self.assertEqual(len(backend.requests), 1)
        next_pts = pts[: base_idx + 12 + 1]
        next_as_of = next_pts[-1].timestamp_utc
        next_ctx = ForecastContext(hp, next_as_of, "UTC", SeriesHistory(hp, next_pts[0].timestamp_utc, next_as_of, next_pts))
        fc_next = fitted.predict(next_ctx, ForecastRequest(next_as_of, 7 * 86_400, 0.999))
        assert fc_next is not None and math.isfinite(fc_next.predicted_kw)
        self.assertEqual(len(backend.requests), 2)


if __name__ == "__main__":
    unittest.main()
