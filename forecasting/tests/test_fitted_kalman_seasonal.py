from __future__ import annotations

import hashlib
import json
import math
import unittest

import numpy as np
from numpy.typing import NDArray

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
from forecasting.trainable.fitted_kalman_seasonal import (
    FITTED_KALMAN_FORMAT_VERSION,
    FITTED_KALMAN_MODEL_NAME,
    FITTED_KALMAN_MODEL_VERSION,
    FittedKalmanConfig,
    FittedKalmanSeasonalCodec,
    FittedKalmanSeasonalForecaster,
    FittedKalmanSeasonalTrainable,
    FittedKalmanSeasonalV1Codec,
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
    def test_registry_discovery_v2_roundtrip_and_v1_compatibility(self) -> None:
        reg = default_registry((FITTED_KALMAN_MODEL_NAME,))
        self.assertIn(FITTED_KALMAN_MODEL_NAME, reg.trainable_names)
        self.assertIn((FITTED_KALMAN_MODEL_NAME, "1"), reg.codec_keys)
        self.assertIn((FITTED_KALMAN_MODEL_NAME, "2"), reg.codec_keys)
        trainer = reg.create_trainable(
            FITTED_KALMAN_MODEL_NAME,
            {"train_lookback_seconds": 5 * 86_400, "predict_lookback_seconds": 5 * 86_400},
        )
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 5, entities=25)
        fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
        assert isinstance(fitted, FittedKalmanSeasonalForecaster)
        self.assertIsNone(fitted.series_tails[hp.canonical_id].tod_multipliers)
        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("kalman-2", (hp,), ctx.as_of_utc, 3600, 0.999, ctx.as_of_utc)
        manifest = store.save(fitted, prov)
        self.assertEqual((manifest.model_version, manifest.format_version), (FITTED_KALMAN_MODEL_VERSION, FITTED_KALMAN_FORMAT_VERSION))
        reloaded = store.load("kalman-2").forecaster
        req50 = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.50)
        req999 = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        f50 = reloaded.predict(ctx, req50)
        f999 = reloaded.predict(ctx, req999)
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertAlmostEqual(f999.predicted_kw, fitted.predict(ctx, req999).predicted_kw)  # type: ignore[union-attr]

        v1_cfg = FittedKalmanConfig(train_lookback_seconds=5 * 86_400, predict_lookback_seconds=5 * 86_400)
        v1_tail = EvtConformalTail(0.95, 1.5, 0.5, 0.05, 0.0, 1.5, 2.5, 1.0, 50, 5).to_dict()
        v1_bytes = json.dumps({
            "config": v1_cfg.to_dict(), "phi": 0.9, "level_snr": 0.25, "slope_snr": 0.02,
            "tail": v1_tail, "series_tails": {}, "is_cold_start": False,
        }, sort_keys=True).encode("utf-8")
        v1_manifest = ArtifactManifest(
            "kalman-v1", FITTED_KALMAN_MODEL_NAME, "1", "1", (hp,), ctx.as_of_utc, 3600, 0.999,
            HistorySpec(v1_cfg.predict_lookback_seconds), ctx.as_of_utc,
            hashlib.sha256(v1_bytes).hexdigest(), len(v1_bytes),
        )
        v1_loaded = FittedKalmanSeasonalV1Codec().deserialize(v1_bytes, v1_manifest)
        self.assertEqual(v1_loaded.spec.version, "1")
        self.assertIsNone(v1_loaded.tail.n_eff)
        self.assertIsNotNone(v1_loaded.predict(ctx, req999))
        with self.assertRaises(ValueError):
            FittedKalmanSeasonalCodec().deserialize(v1_bytes, manifest)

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

    def test_lfilter_kalman_matches_scalar_reference_with_nan_gaps_and_edges(self) -> None:
        from forecasting.trainable.fitted_kalman_seasonal import _filter_kalman

        rng = np.random.default_rng(123)
        gapped = rng.normal(0.0, 10.0, size=1500)
        gapped[:5], gapped[200:203], gapped[600:625], gapped[-4:] = np.nan, np.nan, np.nan, np.nan
        for arr in (np.empty(0), np.full(12, np.nan), rng.normal(0.0, 5.0, size=1200), gapped):
            for phi, l_snr, s_snr in ((0.90, 0.25, 0.02), (0.30, 0.05, 0.001), (0.97, 2.0, 0.5)):
                fast = _filter_kalman(arr, phi, l_snr, s_snr)
                slow = _reference_filter_kalman(arr, phi, l_snr, s_snr)
                for a, b in zip(fast, slow, strict=True):
                    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def _reference_filter_kalman(
    res: NDArray[np.float64], phi: float, l_snr: float, s_snr: float
) -> tuple[NDArray[np.float64], ...]:
    from forecasting.trainable.fitted_kalman_seasonal import _kalman_scalar_step

    n, phi2 = res.size, phi * phi
    lvl, slp = np.zeros(n), np.zeros(n)
    p00, p01 = np.ones(n), np.zeros(n)
    p11 = np.full(n, s_snr / max(1.0 - phi2, 1e-4))
    l_c, b_c, c00, c01, c11, started = 0.0, 0.0, 1.0, 0.0, float(p11[0]) if n else 0.0, False
    for i in range(n):
        v = float(res[i])
        if not started:
            if math.isfinite(v):
                l_c, started = v, True
        else:
            l_c, b_c, c00, c01, c11, _ = _kalman_scalar_step(v, l_c, b_c, c00, c01, c11, phi, phi2, l_snr, s_snr)
        lvl[i], slp[i], p00[i], p01[i], p11[i] = l_c, b_c, c00, c01, c11
    return lvl, slp, p00, p01, p11


if __name__ == "__main__":
    unittest.main()
