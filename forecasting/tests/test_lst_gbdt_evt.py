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
from forecasting.trainable.lst_gbdt_evt import LST_GBDT_MODEL_NAME, LstGbdtEvtTrainable

_T0 = 1_764_547_200


def _make_context(
    series: SeriesRef, n_steps: int, *, tz_name: str = "UTC", base_kw: float = 200.0, entities: int = 12, seed: int = 9
) -> ForecastContext:
    rng = np.random.default_rng(seed)
    pts = [
        HistoryPoint(
            timestamp_utc=_T0 + i * INTERVAL_SECONDS,
            load_kw=base_kw + 30.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0) + float(rng.normal(0.0, 5.0)),
            active_entities=entities,
        )
        for i in range(n_steps)
    ]
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone=tz_name, target=hist)


class LstGbdtEvtTest(unittest.TestCase):
    def test_registry_joint_fit_and_json_codec_roundtrip(self) -> None:
        reg = default_registry((LST_GBDT_MODEL_NAME,))
        self.assertIn(LST_GBDT_MODEL_NAME, reg.trainable_names)
        trainer = reg.create_trainable(
            LST_GBDT_MODEL_NAME,
            {
                "train_lookback_seconds": 5 * 86_400,
                "predict_lookback_seconds": 5 * 86_400,
                "num_boost_round": 20,
                "scale_boost_round": 10,
                "num_threads": 1,
            },
        )
        hp = SeriesRef("heatpump", "fleet_total")
        nz = SeriesRef("nz_emi", "total", key="NZ")
        ctx_hp = _make_context(hp, 288 * 5, base_kw=120.0, entities=20, seed=1)
        ctx_nz = _make_context(nz, 288 * 5, tz_name="Pacific/Auckland", base_kw=4200.0, entities=1, seed=2)
        fitted = trainer.fit((ctx_hp, ctx_nz), horizon_seconds=3600, target_quantile=0.999)
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("lst-gbdt-1", (hp, nz), ctx_hp.as_of_utc, 3600, 0.999, ctx_hp.as_of_utc)
        store.save(fitted, prov)
        reloaded = store.load("lst-gbdt-1").forecaster
        req50 = ForecastRequest(ctx_nz.as_of_utc, 3600, 0.50)
        req999 = ForecastRequest(ctx_nz.as_of_utc, 3600, 0.999)
        f50 = reloaded.predict(ctx_nz, req50)
        f999 = reloaded.predict(ctx_nz, req999)
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertAlmostEqual(f999.predicted_kw, fitted.predict(ctx_nz, req999).predicted_kw, places=6)  # type: ignore[union-attr]

    def test_cold_start_and_staleness_abstention(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 18, base_kw=100.0, entities=1)
        trainer = LstGbdtEvtTrainable(train_lookback_seconds=86_400, predict_lookback_seconds=86_400, num_threads=1)
        fitted = trainer.fit((short_ctx,), horizon_seconds=3600, target_quantile=0.999)
        fc = fitted.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc, 3600, 0.999))
        assert fc is not None
        self.assertIn(("cold_start", "true"), fc.metadata)
        self.assertIsNone(fitted.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc + 7200, 3600, 0.999)))


if __name__ == "__main__":
    unittest.main()
