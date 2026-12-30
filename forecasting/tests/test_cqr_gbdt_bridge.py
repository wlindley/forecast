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
from forecasting.trainable._oof_tail import EvtConformalTail
from forecasting.trainable.cqr_gbdt_bridge import (
    CQR_GBDT_FORMAT_VERSION,
    CQR_GBDT_MODEL_NAME,
    CQR_GBDT_MODEL_VERSION,
    CqrGbdtBridgeCodec,
    CqrGbdtBridgeConfig,
    CqrGbdtBridgeForecaster,
    CqrGbdtBridgeTrainable,
    CqrGbdtBridgeV1Codec,
)

_T0 = 1_764_547_200


def _make_context(
    series: SeriesRef, n_steps: int, *, tz_name: str = "UTC", base_kw: float = 200.0, entities: int = 12, seed: int = 13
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


class CqrGbdtBridgeTest(unittest.TestCase):
    def test_registry_fit_and_v2_v1_codec_roundtrip(self) -> None:
        reg = default_registry((CQR_GBDT_MODEL_NAME,))
        self.assertIn(CQR_GBDT_MODEL_NAME, reg.trainable_names)
        self.assertIn((CQR_GBDT_MODEL_NAME, "1"), reg.codec_keys)
        self.assertIn((CQR_GBDT_MODEL_NAME, "2"), reg.codec_keys)
        trainer = reg.create_trainable(
            CQR_GBDT_MODEL_NAME,
            {
                "train_lookback_seconds": 5 * 86_400,
                "predict_lookback_seconds": 5 * 86_400,
                "num_boost_round": 20,
                "num_threads": 1,
            },
        )
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 5, base_kw=180.0, entities=15)
        fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("cqr-gbdt-2", (hp,), ctx.as_of_utc, 3600, 0.999, ctx.as_of_utc)
        manifest = store.save(fitted, prov)
        self.assertEqual((manifest.model_version, manifest.format_version), (CQR_GBDT_MODEL_VERSION, CQR_GBDT_FORMAT_VERSION))
        reloaded = store.load("cqr-gbdt-2").forecaster
        f50 = reloaded.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.50))
        f999 = reloaded.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.999))
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertAlmostEqual(f999.predicted_kw, fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.999)).predicted_kw, places=6)  # type: ignore[union-attr]

        v1_cfg = CqrGbdtBridgeConfig(train_lookback_seconds=5 * 86_400, predict_lookback_seconds=5 * 86_400)
        v1_tail = EvtConformalTail(0.95, 1.5, 0.5, 0.05, 0.0, 1.5, 2.5, 1.0, 40, 4).to_dict()
        v1_bytes = json.dumps({
            "format_version": "2", "config": v1_cfg.to_dict(), "q50_model_str": None, "qhi_model_str": None,
            "spread_floor": 0.05, "tail": v1_tail, "series_tails": {}, "is_cold_start": True,
        }, sort_keys=True).encode("utf-8")
        v1_manifest = ArtifactManifest(
            "cqr-v1", CQR_GBDT_MODEL_NAME, "1", "2", (hp,), ctx.as_of_utc, 3600, 0.999,
            HistorySpec(v1_cfg.predict_lookback_seconds), ctx.as_of_utc,
            hashlib.sha256(v1_bytes).hexdigest(), len(v1_bytes),
        )
        v1_loaded = CqrGbdtBridgeV1Codec().deserialize(v1_bytes, v1_manifest)
        self.assertEqual(v1_loaded.spec.version, "1")
        self.assertIsNone(v1_loaded.tail.n_eff)
        self.assertIsNotNone(v1_loaded.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.999)))
        with self.assertRaises(ValueError):
            CqrGbdtBridgeCodec().deserialize(v1_bytes, manifest)
        legacy_v1_manifest = ArtifactManifest(
            "cqr-v1-legacy", CQR_GBDT_MODEL_NAME, "1", "1", (hp,), ctx.as_of_utc, 3600, 0.999,
            HistorySpec(v1_cfg.predict_lookback_seconds), ctx.as_of_utc,
            hashlib.sha256(v1_bytes).hexdigest(), len(v1_bytes),
        )
        with self.assertRaises(ValueError):
            CqrGbdtBridgeV1Codec().deserialize(v1_bytes, legacy_v1_manifest)

    def test_cold_start_and_staleness_abstention(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 18, base_kw=100.0, entities=1)
        trainer = CqrGbdtBridgeTrainable(train_lookback_seconds=86_400, predict_lookback_seconds=86_400, num_threads=1)
        fitted = trainer.fit((short_ctx,), horizon_seconds=3600, target_quantile=0.999)
        assert isinstance(fitted, CqrGbdtBridgeForecaster)
        fc = fitted.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc, 3600, 0.999))
        assert fc is not None
        self.assertIn(("cold_start", "true"), fc.metadata)
        self.assertIsNone(fitted.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc + 7200, 3600, 0.999)))

    def test_cqr_1m_non_cold_start_on_45d_loso_single_and_120d(self) -> None:
        self.assertEqual(CqrGbdtBridgeConfig().train_lookback_seconds, 120 * 86_400)
        hp = SeriesRef("heatpump", "fleet_total")
        nz = SeriesRef("nz_emi", "total", key="NZ")
        horizon = 30 * 86_400
        trainer = CqrGbdtBridgeTrainable(num_boost_round=10, num_threads=1)
        ctx_hp_45 = _make_context(hp, 288 * 45, base_kw=180.0, entities=12, seed=13)
        ctx_nz_45 = _make_context(nz, 288 * 45, tz_name="Pacific/Auckland", base_kw=4000.0, entities=1, seed=29)
        ctx_hp_120 = _make_context(hp, 288 * 120, base_kw=180.0, entities=12, seed=17)
        for train_ctxs, eval_ctx in (
            ((ctx_hp_45, ctx_nz_45), ctx_hp_45),
            ((ctx_hp_45,), ctx_hp_45),
            ((ctx_hp_120,), ctx_hp_120),
        ):
            fitted = trainer.fit(train_ctxs, horizon_seconds=horizon, target_quantile=0.999)
            f50 = fitted.predict(eval_ctx, ForecastRequest(eval_ctx.as_of_utc, horizon, 0.50))
            f999 = fitted.predict(eval_ctx, ForecastRequest(eval_ctx.as_of_utc, horizon, 0.999))
            assert f50 is not None and f999 is not None
            self.assertIn(("cold_start", "false"), f999.metadata)
            self.assertGreater(f999.predicted_kw, f50.predicted_kw)
            self.assertTrue(math.isfinite(f999.predicted_kw))

    def test_cqr_intermediate_grid_lengths_and_codec_format_version(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        horizon = 30 * 86_400
        trainer = CqrGbdtBridgeTrainable(num_boost_round=8, num_threads=1)
        for n_steps in (8665, 10000, 12958):
            ctx = _make_context(hp, n_steps, base_kw=160.0, entities=10, seed=19)
            fitted = trainer.fit((ctx,), horizon_seconds=horizon, target_quantile=0.999)
            fc = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon, 0.999))
            assert fc is not None
            self.assertTrue(math.isfinite(fc.predicted_kw))
        old_manifest = ArtifactManifest(
            "cqr-old", CQR_GBDT_MODEL_NAME, CQR_GBDT_MODEL_VERSION, "1",
            (hp,), ctx.as_of_utc, horizon, 0.999, fitted.spec.history, ctx.as_of_utc, "0" * 64, 2,
        )
        with self.assertRaises(ValueError):
            CqrGbdtBridgeCodec().deserialize(b"{}", old_manifest)
        cur_manifest = ArtifactManifest(
            "cqr-cur", CQR_GBDT_MODEL_NAME, CQR_GBDT_MODEL_VERSION, CQR_GBDT_FORMAT_VERSION,
            (hp,), ctx.as_of_utc, horizon, 0.999, fitted.spec.history, ctx.as_of_utc, "0" * 64, 2,
        )
        with self.assertRaises(ValueError):
            CqrGbdtBridgeCodec().deserialize(b'{"format_version":"1"}', cur_manifest)


if __name__ == "__main__":
    unittest.main()
