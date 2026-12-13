"""Boundary tests for `forecasting.baselines.ramp_blended_seasonal`."""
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
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalCodec, RampBlendedSeasonalForecaster
from forecasting.models import (
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import ForecasterRegistry
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (Monday)
SERIES = SeriesRef("heatpump", "fleet_total")


def _local_diurnal(ts: int, tz: ZoneInfo) -> float:
    dt = datetime.fromtimestamp(ts, tz=tz)
    tod = (dt.hour * 3600 + dt.minute * 60 + dt.second) / 86_400.0
    weekend_shift = -8.0 if dt.weekday() >= 5 else 0.0
    return 100.0 + weekend_shift + 30.0 * math.sin(2.0 * math.pi * tod)


def _make_context(
    points: tuple[HistoryPoint, ...],
    *,
    start_utc: int,
    as_of_utc: int,
    tz: str = "UTC",
    series: SeriesRef = SERIES,
) -> ForecastContext:
    return ForecastContext(series, as_of_utc, tz, SeriesHistory(series, start_utc, as_of_utc, points))


class RampBlendedSeasonalCoreTest(unittest.TestCase):
    def test_horizon_blending_tracks_ramp_short_and_seasonal_long(self) -> None:
        tz = ZoneInfo("UTC")
        days = 21
        n_steps = days * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts: list[HistoryPoint] = []
        for i in range(n_steps):
            ts = T0 + i * INTERVAL_SECONDS
            val = _local_diurnal(ts, tz)
            if i >= n_steps - 7:
                # Inject a steady +4 kW / 5m upward ramp in the final 30 minutes.
                val += 4.0 * (i - (n_steps - 7))
            pts.append(HistoryPoint(ts, val, 1))
        ctx = _make_context(tuple(pts), start_utc=T0, as_of_utc=origin, tz="UTC")
        model = RampBlendedSeasonalForecaster(lookback_seconds=days * 86_400)
        self.assertIsInstance(model, Forecaster)

        fc_5m = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=300, target_quantile=0.5))
        fc_1h = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_6h = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=21_600, target_quantile=0.5))
        assert fc_5m is not None and fc_1h is not None and fc_6h is not None

        latest_val = pts[-1].load_kw
        assert latest_val is not None
        seas_6h = _local_diurnal(origin + 21_600, tz)
        # 5m tracks the upward ramp closely; 6h reverts near the seasonal target; weights decay monotonically.
        self.assertGreater(fc_5m.predicted_kw, latest_val + 2.0)
        self.assertLess(abs(fc_6h.predicted_kw - seas_6h), 8.0)
        w_5m = float(fc_5m.metadata_dict["blend_weight"])
        w_1h = float(fc_1h.metadata_dict["blend_weight"])
        w_6h = float(fc_6h.metadata_dict["blend_weight"])
        self.assertGreater(w_5m, w_1h)
        self.assertGreater(w_1h, w_6h)
        self.assertLess(w_6h, 0.01)

    def test_theil_sen_slope_resists_single_5m_spike(self) -> None:
        n_steps = 7 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        clean_pts: list[HistoryPoint] = []
        spiky_pts: list[HistoryPoint] = []
        for i in range(n_steps):
            ts = T0 + i * INTERVAL_SECONDS
            val = 100.0 + (2.0 * (i - (n_steps - 7)) if i >= n_steps - 7 else 0.0)
            clean_pts.append(HistoryPoint(ts, val, 1))
            spike = 500.0 if i == n_steps - 4 else 0.0
            spiky_pts.append(HistoryPoint(ts, val + spike, 1))

        model = RampBlendedSeasonalForecaster(lookback_seconds=7 * 86_400)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=300, target_quantile=0.5)
        fc_clean = model.predict(_make_context(tuple(clean_pts), start_utc=T0, as_of_utc=origin), req)
        fc_spiky = model.predict(_make_context(tuple(spiky_pts), start_utc=T0, as_of_utc=origin), req)
        assert fc_clean is not None and fc_spiky is not None
        # Single +500 kW spike inside the slope window must not cause wild overshoot.
        self.assertLess(abs(fc_spiky.predicted_kw - fc_clean.predicted_kw), 5.0)

    def test_dst_spring_forward_and_fall_back_preserve_local_tod(self) -> None:
        cases = (
            ("America/Los_Angeles", datetime(2026, 3, 8, 12, 0, tzinfo=ZoneInfo("America/Los_Angeles"))),
            ("Pacific/Auckland", datetime(2026, 4, 5, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland"))),
        )
        for tz_name, origin_local in cases:
            with self.subTest(tz=tz_name):
                tz = ZoneInfo(tz_name)
                origin = int(origin_local.astimezone(timezone.utc).timestamp())
                start = origin - 14 * 86_400
                pts: list[HistoryPoint] = []
                for ts in range(start, origin + INTERVAL_SECONDS, INTERVAL_SECONDS):
                    dt = datetime.fromtimestamp(ts, tz=tz)
                    # Sharp 80 kW peak specifically at local 18:00 (0 kW baseline elsewhere).
                    val = 180.0 if (dt.hour == 18 and dt.minute == 0) else 100.0
                    pts.append(HistoryPoint(ts, val, 1))
                ctx = _make_context(tuple(pts), start_utc=start, as_of_utc=origin, tz=tz_name)
                model = RampBlendedSeasonalForecaster(lookback_seconds=14 * 86_400)
                fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=21_600, target_quantile=0.5))
                assert fc is not None
                # 12:00 + 6h == 18:00 local after DST jump -> must align on the 180 kW peak!
                self.assertAlmostEqual(fc.predicted_kw, 180.0, delta=2.0)

    def test_active_entities_scaling_invariance_and_opt_out(self) -> None:
        tz = ZoneInfo("UTC")
        n_steps = 14 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts_1x: list[HistoryPoint] = []
        pts_2x: list[HistoryPoint] = []
        pts_step: list[HistoryPoint] = []
        for i in range(n_steps):
            ts = T0 + i * INTERVAL_SECONDS
            per_unit = _local_diurnal(ts, tz) / 10.0
            pts_1x.append(HistoryPoint(ts, per_unit * 10, 10))
            pts_2x.append(HistoryPoint(ts, per_unit * 20, 20))
            n_ent = 20 if i >= n_steps - 4 else 10
            pts_step.append(HistoryPoint(ts, per_unit * n_ent, n_ent))

        req = ForecastRequest(origin_utc=origin, horizon_seconds=1800, target_quantile=0.9)
        norm_model = RampBlendedSeasonalForecaster(lookback_seconds=14 * 86_400, normalize_by_active_entities=True)
        raw_model = RampBlendedSeasonalForecaster(lookback_seconds=14 * 86_400, normalize_by_active_entities=False)

        fc_1x = norm_model.predict(_make_context(tuple(pts_1x), start_utc=T0, as_of_utc=origin), req)
        fc_2x = norm_model.predict(_make_context(tuple(pts_2x), start_utc=T0, as_of_utc=origin), req)
        fc_step_norm = norm_model.predict(_make_context(tuple(pts_step), start_utc=T0, as_of_utc=origin), req)
        fc_step_raw = raw_model.predict(_make_context(tuple(pts_step), start_utc=T0, as_of_utc=origin), req)
        assert fc_1x is not None and fc_2x is not None and fc_step_norm is not None and fc_step_raw is not None

        self.assertAlmostEqual(fc_2x.predicted_kw, 2.0 * fc_1x.predicted_kw, places=6)
        self.assertAlmostEqual(fc_step_norm.predicted_kw, fc_2x.predicted_kw, places=6)
        self.assertNotAlmostEqual(fc_step_raw.predicted_kw, fc_2x.predicted_kw, places=1)

    def test_missingness_staleness_abstention_negative_load_and_param_validation(self) -> None:
        model = RampBlendedSeasonalForecaster(max_staleness_seconds=600, lookback_seconds=86_400)
        req = ForecastRequest(origin_utc=T0, horizon_seconds=3600)
        # Exact staleness boundary (600s) with trailing missing ticks and negative load -> predicts cleanly.
        pts = (HistoryPoint(T0 - 600, -25.0, 2), HistoryPoint(T0 - 300, None, 0), HistoryPoint(T0, None, 0))
        fc = model.predict(_make_context(pts, start_utc=T0 - 600, as_of_utc=T0), req)
        assert fc is not None
        self.assertAlmostEqual(fc.predicted_kw, -25.0, places=6)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")

        # Beyond max_staleness_seconds, empty, and all-missing -> abstain.
        stale = _make_context((HistoryPoint(T0 - 900, 10.0, 1),), start_utc=T0 - 900, as_of_utc=T0)
        self.assertIsNone(model.predict(stale, req))
        empty = _make_context((), start_utc=T0 + 300, as_of_utc=T0)
        self.assertIsNone(model.predict(empty, req))
        all_none = _make_context((HistoryPoint(T0, None, 0),), start_utc=T0, as_of_utc=T0)
        self.assertIsNone(model.predict(all_none, req))

        # Lookahead rejected.
        future_ctx = _make_context((HistoryPoint(T0 + 300, 10.0, 1),), start_utc=T0 + 300, as_of_utc=T0 + 300)
        with self.assertRaises(ValueError):
            model.predict(future_ctx, req)

        # Invalid parameters rejected.
        bad_kwargs: tuple[dict[str, object], ...] = (
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 150},
            {"max_staleness_seconds": True},
            {"lookback_seconds": 3600, "max_staleness_seconds": 3600},
            {"slope_window_seconds": 0},
            {"phi": -0.01},
            {"phi": 1.0},
            {"phi": float("nan")},
            {"tau_ramp_seconds": 0.0},
            {"tau_level_seconds": -10.0},
            {"residual_stride_seconds": 0},
            {"residual_half_life_days": 0.0},
            {"normalize_by_active_entities": 1},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RampBlendedSeasonalForecaster(**kwargs)  # type: ignore[arg-type]


class RampBlendedSeasonalCalibrationAndCodecTest(unittest.TestCase):
    def test_quantile_monotonicity_and_high_coverage_on_heteroscedastic_noise(self) -> None:
        rng = np.random.default_rng(42)
        tz = ZoneInfo("UTC")
        total_steps = 28 * 288
        all_pts: list[HistoryPoint] = []
        for i in range(total_steps):
            ts = T0 + i * INTERVAL_SECONDS
            tod = i % 288
            # Higher volatility during daytime/evening hours (07:00..21:00) than overnight.
            sigma = 5.0 if 84 <= tod < 252 else 1.5
            load = _local_diurnal(ts, tz) + float(rng.normal(0.0, sigma))
            all_pts.append(HistoryPoint(ts, load, 1))

        model = RampBlendedSeasonalForecaster(lookback_seconds=21 * 86_400)
        pers = PersistenceForecaster()
        origin_idx = 21 * 288
        origin = T0 + origin_idx * INTERVAL_SECONDS
        ctx0 = _make_context(tuple(all_pts[: origin_idx + 1]), start_utc=T0, as_of_utc=origin)
        fc_50 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_90 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.9))
        fc_999 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_90 is not None and fc_999 is not None
        self.assertLess(fc_50.predicted_kw, fc_90.predicted_kw)
        self.assertLess(fc_90.predicted_kw, fc_999.predicted_kw)
        self.assertGreater(int(fc_999.metadata_dict["calibration_residuals"]), 100)
        self.assertGreater(float(fc_999.metadata_dict["effective_samples"]), 50.0)

        covered, model_losses, pers_losses = 0, [], []
        eval_origins = range(21 * 288, total_steps - 12, 12)
        for idx in eval_origins:
            orig_ts = T0 + idx * INTERVAL_SECONDS
            start_idx = max(0, idx - 21 * 288 + 1)
            ctx = _make_context(tuple(all_pts[start_idx : idx + 1]), start_utc=T0 + start_idx * INTERVAL_SECONDS, as_of_utc=orig_ts)
            req = ForecastRequest(origin_utc=orig_ts, horizon_seconds=3600, target_quantile=0.999)
            fc_m, fc_p = model.predict(ctx, req), pers.predict(ctx, req)
            actual = all_pts[idx + 12].load_kw
            assert fc_m is not None and fc_p is not None and actual is not None
            if fc_m.predicted_kw >= actual:
                covered += 1
            model_losses.append(pinball_loss(fc_m.predicted_kw, actual, quantile=0.999))
            pers_losses.append(pinball_loss(fc_p.predicted_kw, actual, quantile=0.999))
        self.assertGreaterEqual(covered / len(model_losses), 0.99)
        self.assertLess(sum(model_losses), sum(pers_losses))

    def test_cold_start_short_history_and_constant_series_calibration(self) -> None:
        rng = np.random.default_rng(7)
        tz = ZoneInfo("UTC")
        day_steps = 288
        origin = T0 + (day_steps - 1) * INTERVAL_SECONDS
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _local_diurnal(T0 + i * INTERVAL_SECONDS, tz) + float(rng.normal(0.0, 3.0)), 1) for i in range(day_steps))
        model = RampBlendedSeasonalForecaster(lookback_seconds=7 * 86_400)
        ctx_1d = _make_context(pts, start_utc=T0, as_of_utc=origin)
        fc_50 = model.predict(ctx_1d, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_999 = model.predict(ctx_1d, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_999 is not None
        self.assertGreater(int(fc_999.metadata_dict["calibration_residuals"]), 0)
        self.assertGreater(fc_999.predicted_kw, fc_50.predicted_kw)

        # History shorter than horizon -> uncalibrated finite forecast (0 residuals, no abstention).
        short_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 50.0 + i, 1) for i in range(6))
        short_ctx = _make_context(short_pts, start_utc=T0, as_of_utc=T0 + 5 * INTERVAL_SECONDS)
        fc_short = model.predict(short_ctx, ForecastRequest(origin_utc=T0 + 5 * INTERVAL_SECONDS, horizon_seconds=3600))
        assert fc_short is not None
        self.assertEqual(fc_short.metadata_dict["calibration_residuals"], "0")
        self.assertTrue(math.isfinite(fc_short.predicted_kw))

        # Constant flat series -> zero MAD handled cleanly without NaN/Inf.
        flat_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 42.0, 1) for i in range(60))
        flat_ctx = _make_context(flat_pts, start_utc=T0, as_of_utc=T0 + 59 * INTERVAL_SECONDS)
        fc_flat = model.predict(flat_ctx, ForecastRequest(origin_utc=T0 + 59 * INTERVAL_SECONDS, horizon_seconds=3600))
        assert fc_flat is not None
        self.assertAlmostEqual(fc_flat.predicted_kw, 42.0, places=6)

    def test_codec_json_roundtrip_strict_validation_and_latency(self) -> None:
        model = RampBlendedSeasonalForecaster(
            max_staleness_seconds=900, lookback_seconds=28 * 86_400, slope_window_seconds=1200,
            phi=0.8, tau_ramp_seconds=1800.0, tau_level_seconds=7200.0,
            residual_stride_seconds=900, residual_half_life_days=7.0, normalize_by_active_entities=False,
        )
        codec = RampBlendedSeasonalCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed, model.params_dict())

        reg = ForecasterRegistry()
        reg.register_codec(codec)
        store = InMemoryForecasterStore(reg)
        manifest = store.save(model, ArtifactProvenance("rbs-1", (SERIES,), T0, 3600, 0.999, T0))
        loaded = store.load("rbs-1").forecaster
        assert isinstance(loaded, RampBlendedSeasonalForecaster)
        self.assertEqual(loaded.params_dict(), model.params_dict())

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        for bad_payload in (b"[]", b"{}", json.dumps({**parsed, "extra": 1}).encode("utf-8")):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)

        # Latency smoke test on full 35-day (10,080-point) Pacific/Auckland context across DST.
        n_steps = 35 * 288
        dst_origin = int(datetime(2026, 4, 10, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland")).astimezone(timezone.utc).timestamp())
        dst_start = dst_origin - (n_steps - 1) * INTERVAL_SECONDS
        pts = tuple(HistoryPoint(dst_start + i * INTERVAL_SECONDS, 100.0 + 15.0 * math.sin(i / 45.0), 5) for i in range(n_steps))
        ctx = _make_context(pts, start_utc=dst_start, as_of_utc=dst_origin, tz="Pacific/Auckland")
        req = ForecastRequest(origin_utc=dst_origin, horizon_seconds=3600, target_quantile=0.999)
        fast_model = RampBlendedSeasonalForecaster()
        self.assertIsNotNone(fast_model.predict(ctx, req))  # warmup
        samples_ms: list[float] = []
        for _ in range(15):
            t_start = time.perf_counter()
            fc = fast_model.predict(ctx, req)
            samples_ms.append((time.perf_counter() - t_start) * 1000.0)
            self.assertIsNotNone(fc)
        self.assertLess(sorted(samples_ms)[len(samples_ms) // 2], 50.0)

        from forecasting.registry import default_registry
        reg_rbs = default_registry().create("ramp_blended_seasonal", {"phi": 0.85, "tau_ramp_seconds": 1800})
        assert isinstance(reg_rbs, RampBlendedSeasonalForecaster)
        self.assertEqual(reg_rbs.params_dict()["phi"], 0.85)
        self.assertEqual(reg_rbs.params_dict()["tau_ramp_seconds"], 1800)


if __name__ == "__main__":
    unittest.main()
