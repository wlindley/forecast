from __future__ import annotations

import hashlib
import json
import math
import unittest

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.tests.fakes import StubOffsetForecaster
from forecasting.trainable._oof_tail import EvtConformalTail
from forecasting.trainable.qra_stacking import (
    QRA_STACKING_FORMAT_VERSION,
    QRA_STACKING_MODEL_NAME,
    QRA_STACKING_MODEL_VERSION,
    QraStackingCodec,
    QraStackingConfig,
    QraStackingTrainable,
    QraStackingV1Codec,
)

_T0 = 1_764_547_200


def _make_context(series: SeriesRef, n_steps: int, *, base_kw: float = 200.0, entities: int = 10) -> ForecastContext:
    rng = np.random.default_rng(17)
    pts = [
        HistoryPoint(
            timestamp_utc=_T0 + i * INTERVAL_SECONDS,
            load_kw=base_kw + 20.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0) + float(rng.normal(0.0, 2.0)),
            active_entities=entities,
        )
        for i in range(n_steps)
    ]
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone="UTC", target=hist)


class QraStackingTest(unittest.TestCase):
    def test_qra_weights_favor_accurate_member(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 4, base_kw=150.0, entities=10)
        good = StubOffsetForecaster("diurnal_ratio", offset_kw=5.0)
        bad = StubOffsetForecaster("fixed_kalman_seasonal", offset_kw=-80.0)
        cfg = QraStackingConfig(
            members=("diurnal_ratio", "fixed_kalman_seasonal"),
            train_lookback_seconds=4 * 86_400,
            predict_lookback_seconds=4 * 86_400,
            eval_origins=24,
            min_eval_rows=8,
        )
        trainer = QraStackingTrainable(cfg, member_forecasters=(good, bad))
        fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
        f50 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.50))
        f999 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.999))
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertGreater(f999.predicted_kw, 120.0)

    def test_registry_v2_roundtrip_v1_compatibility_and_cold_start(self) -> None:
        reg = default_registry((QRA_STACKING_MODEL_NAME,))
        self.assertIn(QRA_STACKING_MODEL_NAME, reg.trainable_names)
        self.assertIn((QRA_STACKING_MODEL_NAME, "1"), reg.codec_keys)
        self.assertIn((QRA_STACKING_MODEL_NAME, "2"), reg.codec_keys)
        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 20, base_kw=100.0, entities=1)
        trainer = reg.create_trainable(
            QRA_STACKING_MODEL_NAME,
            {"train_lookback_seconds": 86_400, "predict_lookback_seconds": 86_400, "eval_origins": 6},
        )
        fitted = trainer.fit((short_ctx,), horizon_seconds=3600, target_quantile=0.999)
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("qra-2", (hp,), short_ctx.as_of_utc, 3600, 0.999, short_ctx.as_of_utc)
        manifest = store.save(fitted, prov)
        self.assertEqual((manifest.model_version, manifest.format_version), (QRA_STACKING_MODEL_VERSION, QRA_STACKING_FORMAT_VERSION))
        reloaded = store.load("qra-2").forecaster
        self.assertEqual(reloaded.spec.name, QRA_STACKING_MODEL_NAME)
        self.assertEqual(reloaded.spec.version, QRA_STACKING_MODEL_VERSION)

        v1_cfg = QraStackingConfig(train_lookback_seconds=86_400, predict_lookback_seconds=86_400, eval_origins=6)
        v1_tail = EvtConformalTail(0.95, 1.5, 0.5, 0.05, 0.0, 1.5, 2.5, 1.0, 20, 4).to_dict()
        v1_bytes = json.dumps({
            "config": v1_cfg.to_dict(), "weights": [0.4, 0.3, 0.3], "bias": 0.0,
            "tail": v1_tail, "series_tails": {}, "is_cold_start": False,
        }, sort_keys=True).encode("utf-8")
        v1_manifest = ArtifactManifest(
            "qra-v1", QRA_STACKING_MODEL_NAME, "1", "1", (hp,), short_ctx.as_of_utc, 3600, 0.999,
            HistorySpec(fitted.spec.history.lookback_seconds), short_ctx.as_of_utc,
            hashlib.sha256(v1_bytes).hexdigest(), len(v1_bytes),
        )
        v1_loaded = QraStackingV1Codec().deserialize(v1_bytes, v1_manifest)
        self.assertEqual(v1_loaded.spec.version, "1")
        self.assertIsNone(v1_loaded.tail.n_eff)
        with self.assertRaises(ValueError):
            QraStackingCodec().deserialize(v1_bytes, manifest)


if __name__ == "__main__":
    unittest.main()
