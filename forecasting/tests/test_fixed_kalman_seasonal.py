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

    def test_dst_spring_forward_and_fall_back_preserve_local_tod(self) -> None:
        cases = (
            ("America/Los_Angeles", datetime(2026, 3, 8, 17, 0, tzinfo=ZoneInfo("America/Los_Angeles"))),
            ("Pacific/Auckland", datetime(2026, 4, 5, 17, 0, tzinfo=ZoneInfo("Pacific/Auckland"))),
        )
        for tz_name, origin_local in cases:
            with self.subTest(tz=tz_name):
                tz = ZoneInfo(tz_name)
                origin = int(origin_local.astimezone(timezone.utc).timestamp())
                start = origin - 21 * 86_400
                pts: list[HistoryPoint] = []
                for ts in range(start, origin + INTERVAL_SECONDS, INTERVAL_SECONDS):
                    dt = datetime.fromtimestamp(ts, tz=tz)
                    val = 190.0 if (dt.hour == 18 and dt.minute == 0) else 100.0
                    pts.append(HistoryPoint(ts, val, 1))
                ctx = _make_context(tuple(pts), start_utc=start, as_of_utc=origin, tz=tz_name)
                model = FixedKalmanSeasonalForecaster(lookback_seconds=21 * 86_400)
                fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
                assert fc is not None
                self.assertAlmostEqual(fc.predicted_kw, 190.0, delta=2.0)

    def test_active_entities_scaling_invariance_and_opt_out(self) -> None:
        tz = ZoneInfo("UTC")
        n_steps = 14 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts_1x: list[HistoryPoint] = []
        pts_2x: list[HistoryPoint] = []
        pts_step: list[HistoryPoint] = []
        for i in range(n_steps):
            ts = T0 + i * INTERVAL_SECONDS
            per_unit = _local_diurnal(ts, tz) / 10.0 + 0.5 * math.sin(i / 7.0)
            pts_1x.append(HistoryPoint(ts, per_unit * 10, 10))
            pts_2x.append(HistoryPoint(ts, per_unit * 20, 20))
            n_ent = 20 if i >= n_steps - 6 else 10
            pts_step.append(HistoryPoint(ts, per_unit * n_ent, n_ent))

        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        norm_model = FixedKalmanSeasonalForecaster(lookback_seconds=14 * 86_400, normalize_by_active_entities=True)
        raw_model = FixedKalmanSeasonalForecaster(lookback_seconds=14 * 86_400, normalize_by_active_entities=False)

        fc_1x = norm_model.predict(_make_context(tuple(pts_1x), start_utc=T0, as_of_utc=origin), req)
        fc_2x = norm_model.predict(_make_context(tuple(pts_2x), start_utc=T0, as_of_utc=origin), req)
        fc_step_norm = norm_model.predict(_make_context(tuple(pts_step), start_utc=T0, as_of_utc=origin), req)
        fc_step_raw = raw_model.predict(_make_context(tuple(pts_step), start_utc=T0, as_of_utc=origin), req)
        assert fc_1x is not None and fc_2x is not None and fc_step_norm is not None and fc_step_raw is not None

        self.assertAlmostEqual(fc_2x.predicted_kw, 2.0 * fc_1x.predicted_kw, places=6)
        self.assertAlmostEqual(fc_step_norm.predicted_kw, fc_2x.predicted_kw, places=6)
        self.assertNotAlmostEqual(fc_step_raw.predicted_kw, fc_2x.predicted_kw, places=1)

        per_mean_ref = SeriesRef("heatpump", "per_active_mean")
        fc_mean = norm_model.predict(
            _make_context(tuple(pts_1x), start_utc=T0, as_of_utc=origin, series=per_mean_ref), req
        )
        fc_mean_raw = raw_model.predict(
            _make_context(tuple(pts_1x), start_utc=T0, as_of_utc=origin, series=per_mean_ref), req
        )
        assert fc_mean is not None and fc_mean_raw is not None
        self.assertAlmostEqual(fc_mean.predicted_kw, fc_mean_raw.predicted_kw, places=6)

    def test_staleness_insufficient_history_negative_load_and_validation(self) -> None:
        model = FixedKalmanSeasonalForecaster(max_staleness_seconds=14_400, lookback_seconds=7 * 86_400)
        n_steps = 2 * 288
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        neg_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, -40.0 + 5.0 * math.sin(i / 15.0), 2)
            for i in range(n_steps)
        )
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fc_neg = model.predict(_make_context(neg_pts, start_utc=T0, as_of_utc=origin), req)
        assert fc_neg is not None
        self.assertLess(fc_neg.predicted_kw, 0.0)

        stale_cut = n_steps - (14_400 // INTERVAL_SECONDS) - 1
        stale_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i >= stale_cut else -40.0, 0 if i >= stale_cut else 2)
            for i in range(n_steps)
        )
        self.assertIsNone(model.predict(_make_context(stale_pts, start_utc=T0, as_of_utc=origin), req))

        boundary_cut = n_steps - (14_400 // INTERVAL_SECONDS)
        boundary_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i >= boundary_cut else -40.0, 0 if i >= boundary_cut else 2)
            for i in range(n_steps)
        )
        self.assertIsNotNone(model.predict(_make_context(boundary_pts, start_utc=T0, as_of_utc=origin), req))

        empty_ctx = _make_context((), start_utc=T0 + 300, as_of_utc=T0)
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=T0, horizon_seconds=3600)))
        short_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 50.0, 1) for i in range(20))
        self.assertIsNone(
            model.predict(
                _make_context(short_pts, start_utc=T0, as_of_utc=T0 + 19 * INTERVAL_SECONDS),
                ForecastRequest(origin_utc=T0 + 19 * INTERVAL_SECONDS, horizon_seconds=3600),
            )
        )

        future_ctx = _make_context((HistoryPoint(T0 + 300, 10.0, 1),), start_utc=T0 + 300, as_of_utc=T0 + 300)
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=T0, horizon_seconds=3600))

        bad_kwargs: tuple[dict[str, object], ...] = (
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 150},
            {"lookback_seconds": 3600, "max_staleness_seconds": 7200},
            {"phi": -0.1},
            {"phi": 1.0},
            {"phi": float("nan")},
            {"level_snr": 0.0},
            {"slope_snr": -0.01},
            {"burn_in_seconds": -300},
            {"lookback_seconds": 3600, "burn_in_seconds": 3600},
            {"innovation_stride_seconds": 0},
            {"min_calibration_samples": 2},
            {"tail_threshold_quantile": 0.5},
            {"tail_threshold_quantile": 0.99},
            {"normalize_by_active_entities": 1},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FixedKalmanSeasonalForecaster(None, **kwargs)


class FixedKalmanSeasonalCalibrationAndCodecTest(unittest.TestCase):
    def test_q999_innovation_calibration_coverage_beats_persistence(self) -> None:
        rng = np.random.default_rng(42)
        tz = ZoneInfo("UTC")
        total_steps = 28 * 288
        all_pts: list[HistoryPoint] = []
        level_err = 0.0
        for i in range(total_steps):
            ts = T0 + i * INTERVAL_SECONDS
            level_err = 0.92 * level_err + float(rng.normal(0.0, 1.5))
            shock = float(rng.standard_t(6)) * 1.8
            load = _local_diurnal(ts, tz) + level_err + shock
            all_pts.append(HistoryPoint(ts, load, 1))

        model = FixedKalmanSeasonalForecaster(lookback_seconds=21 * 86_400)
        pers = PersistenceForecaster()
        origin_idx = 21 * 288
        origin = T0 + origin_idx * INTERVAL_SECONDS
        ctx0 = _make_context(tuple(all_pts[: origin_idx + 1]), start_utc=T0, as_of_utc=origin)

        fc_50 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_90 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.9))
        fc_99 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.99))
        fc_999 = model.predict(ctx0, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_90 is not None and fc_99 is not None and fc_999 is not None
        self.assertLess(fc_50.predicted_kw, fc_90.predicted_kw)
        self.assertLess(fc_90.predicted_kw, fc_99.predicted_kw)
        self.assertLess(fc_99.predicted_kw, fc_999.predicted_kw)
        self.assertGreater(int(fc_999.metadata_dict["calibration_samples"]), 500)

        covered = 0
        model_losses: list[float] = []
        pers_losses: list[float] = []
        for idx in range(21 * 288, total_steps - 12, 12):
            orig_ts = T0 + idx * INTERVAL_SECONDS
            start_idx = max(0, idx - 21 * 288 + 1)
            ctx = _make_context(
                tuple(all_pts[start_idx : idx + 1]),
                start_utc=T0 + start_idx * INTERVAL_SECONDS,
                as_of_utc=orig_ts,
            )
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

    def test_constant_series_and_delayed_as_of_utc(self) -> None:
        n_steps = 288
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 42.0, 1) for i in range(n_steps))
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        model = FixedKalmanSeasonalForecaster(lookback_seconds=7 * 86_400)
        fc_flat = model.predict(
            _make_context(pts, start_utc=T0, as_of_utc=as_of),
            ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999),
        )
        assert fc_flat is not None
        self.assertAlmostEqual(fc_flat.predicted_kw, 42.0, places=6)
        self.assertAlmostEqual(float(fc_flat.metadata_dict["predictive_std_kw"]), 0.0, places=6)

        rng = np.random.default_rng(3)
        noisy_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, 50.0 + float(rng.normal(0.0, 2.0)), 1) for i in range(2 * 288)
        )
        as_of2 = T0 + (2 * 288 - 1) * INTERVAL_SECONDS
        ctx2 = _make_context(noisy_pts, start_utc=T0, as_of_utc=as_of2)
        fc_now = model.predict(ctx2, ForecastRequest(origin_utc=as_of2, horizon_seconds=3600, target_quantile=0.999))
        fc_delayed = model.predict(
            ctx2, ForecastRequest(origin_utc=as_of2 + 1800, horizon_seconds=3600, target_quantile=0.999)
        )
        assert fc_now is not None and fc_delayed is not None
        self.assertGreater(
            float(fc_delayed.metadata_dict["predictive_std_kw"]),
            float(fc_now.metadata_dict["predictive_std_kw"]),
        )

    def test_codec_roundtrip_registry_and_cpu_latency(self) -> None:
        cfg = FixedKalmanSeasonalConfig(
            lookback_seconds=28 * 86_400,
            max_staleness_seconds=7_200,
            phi=0.88,
            level_snr=0.20,
            slope_snr=0.015,
            burn_in_seconds=1_800,
            innovation_stride_seconds=900,
            min_calibration_samples=16,
            tail_threshold_quantile=0.88,
            normalize_by_active_entities=False,
        )
        model = FixedKalmanSeasonalForecaster(config=cfg)
        self.assertIsInstance(model, Forecaster)
        codec = FixedKalmanSeasonalCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        self.assertEqual(codec.model_name, FIXED_KALMAN_SEASONAL_MODEL_NAME)
        self.assertEqual(codec.model_version, FIXED_KALMAN_SEASONAL_MODEL_VERSION)
        self.assertEqual(codec.format_version, FIXED_KALMAN_SEASONAL_FORMAT_VERSION)

        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed, cfg.to_dict())

        reg = ForecasterRegistry()
        reg.register_codec(codec)
        store = InMemoryForecasterStore(reg)
        manifest = store.save(model, ArtifactProvenance("fks-1", (SERIES,), T0, 3600, 0.999, T0))
        loaded = store.load("fks-1").forecaster
        assert isinstance(loaded, FixedKalmanSeasonalForecaster)
        self.assertEqual(loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        with self.assertRaises(TypeError):
            FixedKalmanSeasonalForecaster(config=object())  # type: ignore[arg-type]
        for bad_payload in (b"[]", b"{}", json.dumps({**parsed, "extra": 1}).encode("utf-8")):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)

        default_reg = default_registry()
        self.assertIn(FIXED_KALMAN_SEASONAL_MODEL_NAME, default_reg.names)
        created = default_reg.create(FIXED_KALMAN_SEASONAL_MODEL_NAME, {"phi": 0.85, "max_staleness_seconds": 7200})
        assert isinstance(created, FixedKalmanSeasonalForecaster)
        self.assertEqual(created.config.phi, 0.85)
        self.assertEqual(created.config.max_staleness_seconds, 7200)

        n_steps = 35 * 288
        dst_origin = int(
            datetime(2026, 4, 10, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland")).astimezone(timezone.utc).timestamp()
        )
        dst_start = dst_origin - (n_steps - 1) * INTERVAL_SECONDS
        pts = tuple(
            HistoryPoint(dst_start + i * INTERVAL_SECONDS, 100.0 + 18.0 * math.sin(i / 45.0), 5) for i in range(n_steps)
        )
        ctx = _make_context(pts, start_utc=dst_start, as_of_utc=dst_origin, tz="Pacific/Auckland")
        req = ForecastRequest(origin_utc=dst_origin, horizon_seconds=3600, target_quantile=0.999)
        fast_model = FixedKalmanSeasonalForecaster()
        self.assertIsNotNone(fast_model.predict(ctx, req))
        samples_ms: list[float] = []
        for _ in range(15):
            t_start = time.perf_counter()
            fc = fast_model.predict(ctx, req)
            samples_ms.append((time.perf_counter() - t_start) * 1000.0)
            self.assertIsNotNone(fc)
        self.assertLess(sorted(samples_ms)[len(samples_ms) // 2], 50.0)


if __name__ == "__main__":
    unittest.main()
