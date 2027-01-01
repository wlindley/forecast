from __future__ import annotations

import hashlib
import json
import math
import unittest

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.baselines._chronos3_runtime import DEFAULT_CHRONOS3_MODEL_ID, NATIVE_QUANTILES as C3_NATIVE_QUANTILES
from forecasting.canonical import CANONICAL_BENCHMARK_TARGETS, HORIZON_1H_SECONDS, HORIZON_1M_SECONDS, HORIZON_1W_SECONDS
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
from forecasting.tests.fakes import FakeChronos2Backend, FakeChronos3Backend
from forecasting.trainable._oof_tail import EvtConformalTail
from forecasting.trainable.calibrated_chronos import (
    CALIBRATED_CHRONOS3_MODEL_NAME,
    CALIBRATED_CHRONOS_FORMAT_VERSION,
    CALIBRATED_CHRONOS_MODEL_NAME,
    CALIBRATED_CHRONOS_MODEL_VERSION,
    CHRONOS2_BACKBONE,
    CHRONOS3_BACKBONE,
    CalibratedChronosCodec,
    CalibratedChronosConfig,
    CalibratedChronosForecaster,
    CalibratedChronosTrainable,
    CalibratedChronosV1Codec,
    default_chronos3_calibrated_config,
)

_T0 = 1_764_547_200
_DAY = 86_400


def _make_context(
    series: SeriesRef,
    n_steps: int,
    *,
    tz_name: str = "UTC",
    base_kw: float = 300.0,
    entities: int = 10,
    seed: int = 11,
    heavy_tail: bool = False,
) -> ForecastContext:
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(df=2.5, size=n_steps) * 15.0 if heavy_tail else rng.normal(0.0, 4.0, size=n_steps)
    amp = 4.0 if heavy_tail else 25.0
    phase = float(seed % 24) / 24.0
    pts = [
        HistoryPoint(
            timestamp_utc=_T0 + i * INTERVAL_SECONDS,
            load_kw=base_kw + amp * math.sin(2.0 * math.pi * ((i % 288) / 288.0 + phase)) + float(noise[i]),
            active_entities=entities,
        )
        for i in range(n_steps)
    ]
    as_of = _T0 + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=_T0, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone=tz_name, target=hist)


def _tz_for_series(series: SeriesRef) -> str:
    if series.source == "nz_emi":
        return "Pacific/Auckland"
    if series.source == "nyiso":
        return "America/New_York"
    return "Europe/London"


class CalibratedChronosTest(unittest.TestCase):
    def test_fit_predict_1h_1w_1m_with_fake_backend(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 10, entities=10)
        backend = FakeChronos2Backend(spread=5.0)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=10 * _DAY,
            predict_lookback_seconds=10 * _DAY,
            context_steps=64,
            origins_per_series=8,
            min_valid_points=8,
        )
        trainer = CalibratedChronosTrainable(cfg, backend=backend)
        fitted = trainer.fit((ctx,), horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999)
        f50 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1H_SECONDS, 0.50))
        f999 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999))
        f1w = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1W_SECONDS, 0.999))
        f1m = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1M_SECONDS, 0.999))
        assert f50 is not None and f999 is not None and f1w is not None and f1m is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertTrue(math.isfinite(f1w.predicted_kw) and math.isfinite(f1m.predicted_kw))
        self.assertEqual(fitted.spec.version, CALIBRATED_CHRONOS_MODEL_VERSION)
        self.assertEqual(backend.batch_sizes, [8])

    def test_15_canonical_series_activates_gpd_across_1h_1w_1m_with_zero_lookahead(self) -> None:
        contexts = tuple(
            _make_context(
                target.series,
                288 * 60,
                tz_name=_tz_for_series(target.series),
                base_kw=300.0 if target.series.source == "heatpump" else 4000.0,
                entities=10 if target.series.source == "heatpump" else 1,
                seed=100 + idx,
                heavy_tail=True,
            )
            for idx, target in enumerate(CANONICAL_BENCHMARK_TARGETS)
        )
        cfg = CalibratedChronosConfig(context_steps=64, origins_per_series=28, min_valid_points=24)
        self.assertEqual(cfg.train_lookback_seconds, 60 * _DAY)
        for horizon in (HORIZON_1H_SECONDS, HORIZON_1W_SECONDS, HORIZON_1M_SECONDS):
            with self.subTest(horizon=horizon):
                backend = FakeChronos2Backend(spread=1.0)
                fitted = CalibratedChronosTrainable(cfg, backend=backend).fit(
                    contexts, horizon_seconds=horizon, target_quantile=0.999
                )
                assert isinstance(fitted, CalibratedChronosForecaster)
                self.assertEqual(len(backend.batch_sizes), 15)
                self.assertEqual(len(fitted.series_tails), 15)
                self.assertEqual(set(fitted.family_tails), {"nz_emi", "nyiso"})
                self.assertNotIn("heatpump", fitted.family_tails)
                for fam_name in ("nz_emi", "nyiso"):
                    fam_tail = fitted.family_tails[fam_name]
                    fam_ex = sum(
                        t.n_exceedances for sid, t in fitted.series_tails.items() if sid.startswith(f"{fam_name}/")
                    )
                    self.assertGreaterEqual(fam_ex, 12)
                    self.assertGreaterEqual(fam_tail.n_exceedances, 6)
                    self.assertGreaterEqual(fam_tail.gpd_xi, 0.0)
                    self.assertLessEqual(fam_tail.gpd_xi, 0.20)
                    self.assertNotAlmostEqual(fam_tail.gpd_xi, 0.08, places=6)
                hp_tail = fitted.series_tails["heatpump/fleet_total"]
                self.assertEqual(hp_tail.n_samples, 28)
                self.assertGreaterEqual(hp_tail.gpd_xi, 0.0)
                self.assertLessEqual(hp_tail.gpd_xi, 0.20)
                self.assertGreater(hp_tail.gpd_xi, 0.0)

        spike_ctx = _make_context(SeriesRef("heatpump", "fleet_total"), 288 * 10, entities=1)
        pts = list(spike_ctx.target.points)
        pts[-1] = HistoryPoint(pts[-1].timestamp_utc, 1_000_000.0, 1)
        leaky_check_ctx = ForecastContext(
            spike_ctx.series, spike_ctx.as_of_utc, "UTC",
            SeriesHistory(spike_ctx.series, pts[0].timestamp_utc, spike_ctx.as_of_utc, tuple(pts)),
        )
        probe_backend = FakeChronos2Backend(spread=5.0)
        CalibratedChronosTrainable(
            CalibratedChronosConfig(
                train_lookback_seconds=10 * _DAY, predict_lookback_seconds=10 * _DAY,
                context_steps=64, origins_per_series=12, min_valid_points=8,
            ),
            backend=probe_backend,
        ).fit((leaky_check_ctx,), horizon_seconds=HORIZON_1H_SECONDS)
        for req in probe_backend.requests:
            self.assertLess(float(np.nanmax(req.target)), 10_000.0)

    def test_registry_v2_codec_roundtrip_and_v1_artifact_compatibility(self) -> None:
        reg = default_registry((CALIBRATED_CHRONOS_MODEL_NAME,))
        self.assertIn(CALIBRATED_CHRONOS_MODEL_NAME, reg.trainable_names)
        self.assertIn((CALIBRATED_CHRONOS_MODEL_NAME, "1"), reg.codec_keys)
        self.assertIn((CALIBRATED_CHRONOS_MODEL_NAME, "2"), reg.codec_keys)

        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 20, entities=1)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=_DAY, predict_lookback_seconds=_DAY,
            context_steps=32, origins_per_series=4, min_valid_points=8,
        )
        fitted = CalibratedChronosTrainable(cfg, backend=FakeChronos2Backend()).fit(
            (short_ctx,), horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999
        )
        raw_payload = json.loads(CalibratedChronosCodec().serialize(fitted).decode("utf-8"))
        self.assertNotIn("backbone", raw_payload["config"])
        self.assertNotIn("symmetric_averaging", raw_payload["config"])
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("chronos-v2", (hp,), short_ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999, short_ctx.as_of_utc)
        manifest = store.save(fitted, prov)
        self.assertEqual(manifest.model_version, CALIBRATED_CHRONOS_MODEL_VERSION)
        self.assertEqual(manifest.format_version, CALIBRATED_CHRONOS_FORMAT_VERSION)
        loaded = store.load("chronos-v2").forecaster
        self.assertEqual(loaded.spec.name, CALIBRATED_CHRONOS_MODEL_NAME)
        self.assertEqual(loaded.spec.version, CALIBRATED_CHRONOS_MODEL_VERSION)
        assert isinstance(loaded, CalibratedChronosForecaster)
        self.assertEqual(loaded.config.backbone, CHRONOS2_BACKBONE)
        with self.assertRaises(ValueError):
            CalibratedChronosCodec(CALIBRATED_CHRONOS3_MODEL_NAME).serialize(fitted)

        v1_tail = EvtConformalTail(0.95, 1.5, 0.5, 0.05, 0.0, 1.5, 2.5, 1.0, 20, 4).to_dict()
        v1_payload_dict = {
            "config": {
                "model_id": cfg.model_id,
                "device": cfg.device,
                "train_lookback_seconds": 45 * _DAY,
                "predict_lookback_seconds": 30 * _DAY,
                "max_staleness_seconds": 3600,
                "context_steps": 512,
                "calibration_origins": 48,
                "min_valid_points": 24,
                "normalize_by_active_entities": True,
                "use_calendar_covariates": True,
            },
            "bias": 0.0,
            "tail": v1_tail,
            "series_tails": {},
            "is_cold_start": False,
        }
        v1_bytes = json.dumps(v1_payload_dict, sort_keys=True).encode("utf-8")
        v1_manifest = ArtifactManifest(
            "chronos-v1", CALIBRATED_CHRONOS_MODEL_NAME, "1", "1", (hp,),
            short_ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999, HistorySpec(30 * _DAY),
            short_ctx.as_of_utc, hashlib.sha256(v1_bytes).hexdigest(), len(v1_bytes),
        )
        v1_codec = CalibratedChronosV1Codec()
        v1_loaded = v1_codec.deserialize(v1_bytes, v1_manifest)
        self.assertEqual(v1_loaded.spec.version, "1")
        self.assertEqual(v1_loaded.config.backbone, CHRONOS2_BACKBONE)
        self.assertIsNone(v1_loaded.tail.n_eff)
        self.assertEqual(json.loads(v1_codec.serialize(v1_loaded).decode("utf-8"))["config"]["calibration_origins"], 48)
        with self.assertRaises(ValueError):
            CalibratedChronosCodec().deserialize(v1_bytes, manifest)
        with self.assertRaises(ValueError):
            CalibratedChronosCodec().serialize(v1_loaded)

        spike_ctx = _make_context(hp, 288 * 4, base_kw=300.0, entities=1)
        spike_cfg = CalibratedChronosConfig(
            model_id=DEFAULT_CHRONOS3_MODEL_ID,
            train_lookback_seconds=4 * _DAY,
            predict_lookback_seconds=4 * _DAY,
            context_steps=64,
            origins_per_series=16,
            min_valid_points=8,
            normalize_by_active_entities=False,
            backbone=CHRONOS3_BACKBONE,
        )
        under_backend = FakeChronos3Backend(spread=0.5, tail_df=10.0)
        fitted_under = CalibratedChronosTrainable(
            spike_cfg, backend=under_backend, model_name=CALIBRATED_CHRONOS3_MODEL_NAME
        ).fit((spike_ctx,), horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999)
        f_under = fitted_under.predict(spike_ctx, ForecastRequest(spike_ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999))
        assert f_under is not None
        raw_under_q999 = float(under_backend.predict_quantiles(under_backend.requests[-1])[-1, -1])
        self.assertGreater(f_under.predicted_kw, raw_under_q999)

    def test_chronos3_backbone_registered_anchored_on_native_q999_and_signed_residuals(self) -> None:
        reg = default_registry()
        self.assertIn(CALIBRATED_CHRONOS3_MODEL_NAME, reg.trainable_names)
        self.assertIn((CALIBRATED_CHRONOS3_MODEL_NAME, "1"), reg.codec_keys)
        self.assertIn((CALIBRATED_CHRONOS3_MODEL_NAME, "2"), reg.codec_keys)
        tr3 = reg.create_trainable(CALIBRATED_CHRONOS3_MODEL_NAME)
        self.assertIsInstance(tr3, CalibratedChronosTrainable)
        assert isinstance(tr3, CalibratedChronosTrainable)
        self.assertEqual(tr3.config.backbone, CHRONOS3_BACKBONE)
        self.assertEqual(tr3.config.model_id, DEFAULT_CHRONOS3_MODEL_ID)
        self.assertEqual(tr3.config.context_steps, 2016)

        tr_override = reg.create_trainable(CALIBRATED_CHRONOS_MODEL_NAME, {"backbone": CHRONOS3_BACKBONE})
        assert isinstance(tr_override, CalibratedChronosTrainable)
        self.assertEqual(tr_override.spec.name, CALIBRATED_CHRONOS_MODEL_NAME)
        self.assertEqual(tr_override.config.model_id, DEFAULT_CHRONOS3_MODEL_ID)

        hp = SeriesRef("nz_emi", "region", "SolarExport")
        ctx = _make_context(hp, 288 * 4, base_kw=-200.0, entities=1)
        cfg = CalibratedChronosConfig(
            model_id=DEFAULT_CHRONOS3_MODEL_ID,
            train_lookback_seconds=4 * _DAY,
            predict_lookback_seconds=4 * _DAY,
            context_steps=64,
            origins_per_series=16,
            min_valid_points=8,
            normalize_by_active_entities=False,
            backbone=CHRONOS3_BACKBONE,
        )
        over_backend = FakeChronos3Backend(spread=80.0, tail_df=4.0)
        fitted_over = CalibratedChronosTrainable(
            cfg, backend=over_backend, model_name=CALIBRATED_CHRONOS3_MODEL_NAME
        ).fit((ctx,), horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999)
        self.assertEqual(over_backend.requests[0].quantile_levels, C3_NATIVE_QUANTILES)
        f99 = fitted_over.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1H_SECONDS, 0.99))
        f999 = fitted_over.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999))
        assert f99 is not None and f999 is not None
        self.assertEqual(f999.metadata_dict["backbone"], CHRONOS3_BACKBONE)
        self.assertGreaterEqual(f999.predicted_kw, f99.predicted_kw - 1e-6)
        raw_q999 = float(over_backend.predict_quantiles(over_backend.requests[-1])[-1, -1])
        self.assertLess(f999.predicted_kw, raw_q999)

        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("chronos3-cal-1", (hp,), ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999, ctx.as_of_utc)
        store.save(fitted_over, prov)
        loaded = store.load("chronos3-cal-1").forecaster
        self.assertEqual(loaded.spec.name, CALIBRATED_CHRONOS3_MODEL_NAME)
        self.assertEqual(loaded.spec.version, CALIBRATED_CHRONOS_MODEL_VERSION)
        assert isinstance(loaded, CalibratedChronosForecaster)
        self.assertEqual(loaded.config.backbone, CHRONOS3_BACKBONE)

    def test_chronos3_cold_start_is_neutral_around_native_q999_and_validates_config(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        short_ctx = _make_context(hp, 20, entities=1)
        cfg = CalibratedChronosConfig(
            model_id=DEFAULT_CHRONOS3_MODEL_ID,
            train_lookback_seconds=_DAY,
            predict_lookback_seconds=_DAY,
            context_steps=32,
            origins_per_series=4,
            min_valid_points=8,
            normalize_by_active_entities=False,
            backbone=CHRONOS3_BACKBONE,
        )
        backend = FakeChronos3Backend(spread=5.0, tail_df=5.0)
        fitted = CalibratedChronosTrainable(
            cfg, backend=backend, model_name=CALIBRATED_CHRONOS3_MODEL_NAME
        ).fit((short_ctx,), horizon_seconds=HORIZON_1H_SECONDS, target_quantile=0.999)
        fc = fitted.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc, HORIZON_1H_SECONDS, 0.999))
        assert fc is not None
        self.assertEqual(fc.metadata_dict["cold_start"], "true")
        raw_q999 = float(backend.predict_quantiles(backend.requests[-1])[-1, -1])
        self.assertAlmostEqual(fc.predicted_kw, raw_q999, places=6)

        with self.assertRaises(ValueError):
            CalibratedChronosConfig(backbone="chronos99")
        with self.assertRaises(ValueError):
            CalibratedChronosConfig(backbone=CHRONOS2_BACKBONE, symmetric_averaging=True)
        with self.assertRaises(ValueError):
            CalibratedChronosConfig(context_steps=9000, backbone=CHRONOS2_BACKBONE)
        self.assertEqual(default_chronos3_calibrated_config().backbone, CHRONOS3_BACKBONE)

    def test_1w_predict_reuses_aligned_bucket_cache_across_5m_origins(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        full_ctx = _make_context(hp, 288 * 5 + 24, entities=10)
        pts = full_ctx.target.points
        backend = FakeChronos2Backend(spread=5.0)
        cfg = CalibratedChronosConfig(
            train_lookback_seconds=5 * _DAY,
            predict_lookback_seconds=5 * _DAY,
            context_steps=64,
            origins_per_series=4,
            min_valid_points=8,
        )
        fitted = CalibratedChronosTrainable(cfg, backend=backend).fit((full_ctx,), horizon_seconds=HORIZON_1W_SECONDS)
        backend.requests.clear()
        base_idx = 288 * 5
        for offset in (0, 1, 2, 3):
            sub_pts = pts[: base_idx + offset + 1]
            as_of = sub_pts[-1].timestamp_utc
            ctx = ForecastContext(hp, as_of, "UTC", SeriesHistory(hp, sub_pts[0].timestamp_utc, as_of, sub_pts))
            fc = fitted.predict(ctx, ForecastRequest(as_of, HORIZON_1W_SECONDS, 0.999))
            assert fc is not None and math.isfinite(fc.predicted_kw)
        self.assertEqual(len(backend.requests), 1)
        next_pts = pts[: base_idx + 12 + 1]
        next_as_of = next_pts[-1].timestamp_utc
        next_ctx = ForecastContext(hp, next_as_of, "UTC", SeriesHistory(hp, next_pts[0].timestamp_utc, next_as_of, next_pts))
        fc_next = fitted.predict(next_ctx, ForecastRequest(next_as_of, HORIZON_1W_SECONDS, 0.999))
        assert fc_next is not None and math.isfinite(fc_next.predicted_kw)
        self.assertEqual(len(backend.requests), 2)


if __name__ == "__main__":
    unittest.main()
