from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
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
from forecasting.baselines._evt_math import decluster_exceedances_with_timestamps
from forecasting.baselines.evt_pot_residual import (
    EvtPotResidualCodec,
    EvtPotResidualConfig,
    EvtPotResidualForecaster,
    EvtPotResidualWrapper,
    GpdFit,
    compute_tod_sigma,
    decluster_exceedances,
    fit_gpd_pwm,
    gpd_quantile,
    local_hours,
    small_sample_tail_quantile,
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
from forecasting.registry import default_registry
from forecasting.tests.fakes import DummyForecaster, StubConstantForecaster

T0 = 1_764_547_200
DAY_SEC = 86_400
REF = SeriesRef("heatpump", "fleet_total")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, int, datetime], float | None],
    *,
    tz_name: str = "UTC",
    entities: int = 10,
    ref: SeriesRef = REF,
) -> ForecastContext:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(i, ts, datetime.fromtimestamp(ts, tz))
        pts.append(HistoryPoint(ts, None, 0) if val is None else HistoryPoint(ts, float(val), entities))
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    return ForecastContext(ref, as_of, tz_name, SeriesHistory(ref, start_utc, as_of, tuple(pts)))


class EvtMathPrimitivesTest(unittest.TestCase):
    def test_fit_gpd_pwm_recovers_heavy_tail_and_extrapolates_999(self) -> None:
        rng = np.random.default_rng(42)
        beta_true, xi_true, threshold, q_thr = 0.8, 0.3, 1.5, 0.92
        u_rv = rng.uniform(0.0, 1.0, size=2000)
        exceedances = (beta_true / xi_true) * (np.power(1.0 - u_rv, -xi_true) - 1.0)
        fit = fit_gpd_pwm(exceedances, threshold=threshold, xi_bounds=(-0.2, 0.5))
        self.assertFalse(fit.clamped)
        self.assertAlmostEqual(fit.xi, xi_true, delta=0.06)
        self.assertAlmostEqual(fit.beta, beta_true, delta=0.08)
        self.assertEqual(fit.n_exceedances, 2000)
        q_extrap = gpd_quantile(fit, target_quantile=0.999, threshold_quantile=q_thr)
        expected = threshold + (beta_true / xi_true) * (((1.0 - 0.999) / (1.0 - q_thr)) ** (-xi_true) - 1.0)
        self.assertAlmostEqual(q_extrap, expected, delta=1.2)
        self.assertGreater(q_extrap, gpd_quantile(fit, target_quantile=0.98, threshold_quantile=q_thr))

    def test_gpd_quantile_exponential_limit_when_xi_near_zero(self) -> None:
        fit_zero = GpdFit(threshold=2.0, beta=1.25, xi=0.0, raw_xi=0.0, n_exceedances=50, clamped=False)
        fit_tiny = GpdFit(threshold=2.0, beta=1.25, xi=1e-9, raw_xi=1e-9, n_exceedances=50, clamped=False)
        fit_near = GpdFit(threshold=2.0, beta=1.25, xi=2e-6, raw_xi=2e-6, n_exceedances=50, clamped=False)
        expected = 2.0 - 1.25 * math.log((1.0 - 0.999) / (1.0 - 0.92))
        self.assertAlmostEqual(gpd_quantile(fit_zero, 0.999, 0.92), expected, places=9)
        self.assertAlmostEqual(gpd_quantile(fit_tiny, 0.999, 0.92), expected, places=9)
        self.assertAlmostEqual(gpd_quantile(fit_near, 0.999, 0.92), expected, places=4)
        with self.assertRaises(ValueError):
            gpd_quantile(fit_zero, 0.90, 0.92)

    def test_fit_gpd_pwm_clamps_xi_and_preserves_mean(self) -> None:
        heavy = np.array([0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15, 0.2, 100.0], dtype=np.float64)
        fit_hi = fit_gpd_pwm(heavy, threshold=1.0, xi_bounds=(-0.2, 0.5))
        self.assertTrue(fit_hi.clamped)
        self.assertEqual(fit_hi.xi, 0.5)
        self.assertAlmostEqual(fit_hi.beta / (1.0 - fit_hi.xi), float(np.mean(heavy)), places=9)

        flat = np.full(12, 0.5, dtype=np.float64)
        fit_lo = fit_gpd_pwm(flat, threshold=1.0, xi_bounds=(-0.2, 0.5))
        self.assertTrue(fit_lo.clamped)
        self.assertEqual(fit_lo.xi, -0.2)
        self.assertAlmostEqual(fit_lo.beta / (1.0 - fit_lo.xi), 0.5, places=9)

        with self.assertRaises(ValueError):
            fit_gpd_pwm(np.array([1.0]), threshold=0.0)
        with self.assertRaises(ValueError):
            fit_gpd_pwm(np.array([0.0, 1.0]), threshold=0.0)

    def test_decluster_exceedances_merges_contiguous_runs(self) -> None:
        ts = np.array([0, 3600, 7200, 10800, 18000, 21600, 36000], dtype=np.int64)
        vals = np.array([0.5, 2.0, 4.5, 3.0, 0.2, 2.5, 5.0], dtype=np.float64)
        declustered = decluster_exceedances(ts, vals, threshold=1.0, cluster_gap_seconds=3600)
        np.testing.assert_allclose(declustered, np.array([3.5, 1.5, 4.0]))
        peaks, peak_ts = decluster_exceedances_with_timestamps(ts, vals, threshold=1.0, cluster_gap_seconds=3600)
        np.testing.assert_allclose(peaks, np.array([3.5, 1.5, 4.0]))
        np.testing.assert_array_equal(peak_ts, np.array([7200, 21600, 36000], dtype=np.int64))
        u_peaks, u_ts = decluster_exceedances_with_timestamps(ts[::-1], vals[::-1], threshold=1.0, cluster_gap_seconds=3600)
        np.testing.assert_allclose(u_peaks, np.array([3.5, 1.5, 4.0]))
        np.testing.assert_array_equal(u_ts, np.array([7200, 21600, 36000], dtype=np.int64))
        empty_p, empty_ts = decluster_exceedances_with_timestamps(ts, vals, threshold=10.0, cluster_gap_seconds=3600)
        self.assertEqual((empty_p.size, empty_ts.size), (0, 0))
        with self.assertRaises(ValueError):
            decluster_exceedances(ts[:3], vals, threshold=1.0, cluster_gap_seconds=3600)

    def test_compute_tod_sigma_floor_and_dst_local_hours(self) -> None:
        tz = ZoneInfo("America/Los_Angeles")
        spring_start = int(datetime(2025, 3, 8, 12, 0, tzinfo=timezone.utc).timestamp())
        ts_dst = spring_start + np.arange(48, dtype=np.int64) * 3600
        hours = local_hours(ts_dst, tz)
        expected = np.array([datetime.fromtimestamp(int(t), tz).hour for t in ts_dst], dtype=np.int16)
        np.testing.assert_array_equal(hours, expected)
        self.assertEqual(local_hours(np.empty(0, dtype=np.int64), tz).size, 0)

        rng = np.random.default_rng(7)
        ts = T0 + np.arange(20 * 24, dtype=np.int64) * 3600
        res = np.array([rng.normal(0.0, 10.0 if (i % 24) == 18 else 0.0) for i in range(ts.size)], dtype=np.float64)
        sigma = compute_tod_sigma(ts, res, ZoneInfo("UTC"))
        self.assertEqual(sigma.shape, (24,))
        self.assertTrue(bool(np.all(sigma > 0.0)))
        self.assertGreater(float(sigma[18]), float(sigma[3]) * 2.0)

        zero_sigma = compute_tod_sigma(ts, np.zeros(ts.size, dtype=np.float64), ZoneInfo("UTC"))
        np.testing.assert_allclose(zero_sigma, np.ones(24, dtype=np.float64))

    def test_small_sample_tail_quantile_monotonic_and_constant_safe(self) -> None:
        z = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0], dtype=np.float64)
        q95 = small_sample_tail_quantile(z, threshold=2.0, target_quantile=0.95, threshold_quantile=0.92)
        q999 = small_sample_tail_quantile(z, threshold=2.0, target_quantile=0.999, threshold_quantile=0.92)
        self.assertLessEqual(q95, 3.0)
        self.assertLessEqual(q999, 3.0)
        self.assertGreater(q999, q95)
        flat = np.full(10, 1.5, dtype=np.float64)
        self.assertEqual(small_sample_tail_quantile(flat, 1.5, 0.999, 0.92), 1.5)

    def test_gpd_quantile_uses_declustered_exceedance_rate(self) -> None:
        fit = GpdFit(threshold=2.0, beta=1.0, xi=0.1, raw_xi=0.1, n_exceedances=15, clamped=False)
        q_raw_rate = gpd_quantile(fit, 0.99, 0.92)
        q_cluster_rate = gpd_quantile(fit, 0.99, 0.92, exceedance_rate=0.025)
        self.assertLess(q_cluster_rate, q_raw_rate)
        expected = 2.0 + (1.0 / 0.1) * ((0.01 / 0.025) ** (-0.1) - 1.0)
        self.assertAlmostEqual(q_cluster_rate, expected, places=9)
        with self.assertRaises(ValueError):
            gpd_quantile(fit, 0.99, 0.92, exceedance_rate=0.01)
        with self.assertRaises(ValueError):
            gpd_quantile(fit, 0.99, 0.92, exceedance_rate=0.0)


class EvtPotResidualBehaviorTest(unittest.TestCase):
    def test_heavy_tail_extrapolation_exceeds_empirical_max_and_respects_lower_quantiles(self) -> None:
        rng = np.random.default_rng(123)
        n_days = 42
        n_steps = n_days * 288
        noise = rng.standard_t(df=2.5, size=n_steps) * 2.0

        ctx = _make_context(T0, n_steps, lambda i, _ts, _dt: 100.0 + float(noise[i]))
        stub = StubConstantForecaster(value_kw=100.0, lookback_seconds=3600)
        wrapper = EvtPotResidualWrapper(stub, lookback_seconds=n_days * DAY_SEC, stride_seconds=3600)

        fc_999 = wrapper.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        fc_50 = wrapper.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.5))
        assert fc_999 is not None and fc_50 is not None
        self.assertEqual(fc_999.metadata_dict["tail_mode"], "gpd_pwm")
        self.assertEqual(fc_50.metadata_dict["tail_mode"], "empirical")
        self.assertGreater(float(fc_999.metadata_dict["gpd_xi"]), 0.0)
        self.assertGreater(fc_999.predicted_kw, fc_50.predicted_kw)
        self.assertLessEqual(max(stub.seen_as_of), ctx.as_of_utc)
        self.assertTrue(any(ts <= ctx.as_of_utc - 3600 for ts in stub.seen_as_of))

    def test_diurnal_ratio_default_heavy_tail_and_latency(self) -> None:
        rng = np.random.default_rng(99)
        n_steps = 42 * 288
        spikes = np.where(rng.random(n_steps) < 0.015, rng.pareto(3.0, size=n_steps) * 12.0, rng.normal(0.0, 1.5, size=n_steps))
        ctx = _make_context(
            T0, n_steps,
            lambda i, _ts, dt: 100.0 + 25.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0) + float(spikes[i]),
        )
        model = EvtPotResidualForecaster()
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        timings_ms: list[float] = []
        fc = None
        for _ in range(5):
            t_start = time.perf_counter()
            fc = model.predict(ctx, req)
            timings_ms.append((time.perf_counter() - t_start) * 1000.0)
        assert fc is not None
        self.assertEqual(fc.model_name, "evt_pot_residual")
        self.assertEqual(fc.metadata_dict["base_model"], "diurnal_ratio")
        self.assertEqual(fc.metadata_dict["tail_mode"], "gpd_pwm")
        self.assertTrue(math.isfinite(fc.predicted_kw))
        self.assertLess(min(timings_ms), 50.0)

    def test_persistence_base_and_small_sample_fallback(self) -> None:
        rng = np.random.default_rng(11)
        n_steps = 3 * 288
        vals = 60.0 + rng.normal(0.0, 3.0, size=n_steps)
        ctx = _make_context(T0, n_steps, lambda i, _ts, _dt: float(vals[i]))
        model = EvtPotResidualForecaster(base_model="persistence", lookback_seconds=3 * DAY_SEC, min_exceedances=15)
        fc = model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.metadata_dict["base_model"], "persistence")
        self.assertEqual(fc.metadata_dict["tail_mode"], "empirical_max_fallback")
        self.assertGreater(fc.predicted_kw, float(vals[-1]))

    def test_dst_transitions_spring_forward_and_fall_back(self) -> None:
        rng = np.random.default_rng(5)
        for start_dt, tz_name in (
            (datetime(2025, 2, 20, 0, 0, tzinfo=timezone.utc), "America/Los_Angeles"),
            (datetime(2025, 3, 20, 0, 0, tzinfo=timezone.utc), "Pacific/Auckland"),
        ):
            start_utc = int(start_dt.timestamp())
            n_steps = 25 * 288
            noise = rng.normal(0.0, 2.0, size=n_steps)
            ctx = _make_context(
                start_utc, n_steps,
                lambda i, _ts, dt: 80.0 + 20.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0) + float(noise[i]),
                tz_name=tz_name,
            )
            model = EvtPotResidualForecaster(lookback_seconds=25 * DAY_SEC)
            fc = model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
            assert fc is not None
            self.assertTrue(math.isfinite(fc.predicted_kw))

    def test_abstention_propagation_and_lookahead_guard(self) -> None:
        ctx = _make_context(T0, 10 * 288, lambda _i, _ts, _dt: 50.0)
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        self.assertIsNone(EvtPotResidualWrapper(DummyForecaster()).predict(ctx, req))

        model = EvtPotResidualForecaster()
        stale_req = ForecastRequest(origin_utc=ctx.as_of_utc + 7200, horizon_seconds=3600, target_quantile=0.999)
        self.assertIsNone(model.predict(ctx, stale_req))

        tiny_ctx = _make_context(T0, 10, lambda _i, _ts, _dt: 50.0)
        self.assertIsNone(model.predict(tiny_ctx, ForecastRequest(origin_utc=tiny_ctx.as_of_utc, horizon_seconds=3600)))

        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc - 300, horizon_seconds=3600))


class EvtPotResidualCodecAndConfigTest(unittest.TestCase):
    def test_codec_round_trip_store_and_validation(self) -> None:
        cfg = EvtPotResidualConfig(
            base_model="persistence",
            lookback_seconds=21 * DAY_SEC,
            threshold_quantile=0.90,
            stride_seconds=1800,
            xi_bounds=(-0.15, 0.45),
            min_exceedances=8,
        )
        model = EvtPotResidualForecaster(config=cfg)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.base.spec.name, "persistence")
        self.assertEqual(model.lookback_seconds, 21 * DAY_SEC)
        self.assertEqual(model.threshold_quantile, 0.90)
        self.assertEqual(model.stride_seconds, 1800)
        self.assertEqual(model.xi_bounds, (-0.15, 0.45))
        self.assertEqual(model.min_exceedances, 8)

        codec = EvtPotResidualCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        store = InMemoryForecasterStore(default_registry())
        store.save(model, ArtifactProvenance("evt-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("evt-1").forecaster
        assert isinstance(loaded, EvtPotResidualForecaster)
        self.assertEqual(loaded.config, cfg)

        ctx = _make_context(T0, 10 * 288, lambda i, _ts, _dt: 50.0 + (i % 17) * 0.5)
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(loaded.predict(ctx, req), model.predict(ctx, req))

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        manifest = store.get_manifest("evt-1")
        with self.assertRaises(ValueError):
            codec.deserialize(b"{}", replace(manifest, format_version="999"))
        for bad_payload in (
            b"[]",
            b'{"format_version": "2", "config": {}}',
            b'{"format_version": "1", "config": []}',
            json.dumps({"format_version": "1", "config": {**cfg.to_dict(), "extra": 1}}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)

    def test_config_and_wrapper_validation_and_registry(self) -> None:
        bad_kwargs: tuple[dict[str, object], ...] = (
            {"base_model": "evt_pot_residual"},
            {"base_model": "unknown_model"},
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"stride_seconds": 0},
            {"lookback_seconds": 3600, "stride_seconds": 7200},
            {"threshold_quantile": 0.5},
            {"threshold_quantile": 1.0},
            {"xi_bounds": (-1.0, 0.5)},
            {"xi_bounds": (0.4, 0.2)},
            {"xi_bounds": (-0.2, 1.0)},
            {"xi_bounds": (-0.2,)},
            {"min_exceedances": 1},
            {"unknown_param": 1},
        )
        for kwargs in bad_kwargs:
            with self.assertRaises(ValueError):
                EvtPotResidualForecaster(None, **kwargs)
        with self.assertRaises(TypeError):
            EvtPotResidualForecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EvtPotResidualWrapper("not_a_forecaster")  # type: ignore[arg-type]

        reg_model = default_registry().create("evt_pot_residual", {"threshold_quantile": 0.95, "xi_bounds": [-0.1, 0.4]})
        assert isinstance(reg_model, EvtPotResidualForecaster)
        self.assertEqual(reg_model.config.threshold_quantile, 0.95)
        self.assertEqual(reg_model.config.xi_bounds, (-0.1, 0.4))


if __name__ == "__main__":
    unittest.main()
