from __future__ import annotations

from collections.abc import Callable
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
from forecasting.baselines.fixed_dshw import (
    FixedDshwCodec,
    FixedDshwConfig,
    FixedDshwForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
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
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
DAY_SEC = 86_400
SLOTS_PER_DAY = DAY_SEC // INTERVAL_SECONDS
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, datetime], float | None],
    *,
    tz_name: str = "UTC",
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF_HP,
    omit_none: bool = False,
) -> ForecastContext:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(ts, datetime.fromtimestamp(ts, tz))
        if val is None:
            if not omit_none:
                pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = entities_fn(ts) if entities_fn is not None else 10
            pts.append(HistoryPoint(ts, float(val), ent))
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    return ForecastContext(ref, as_of, tz_name, SeriesHistory(ref, start_utc, as_of, tuple(pts)))


def _double_seasonal_signal(dt: datetime, *, base: float = 100.0) -> float:
    slot = (dt.hour * 60 + dt.minute) // 5
    dow = dt.weekday()
    daily = 24.0 * math.sin(2.0 * math.pi * slot / SLOTS_PER_DAY) - 8.0 * math.cos(4.0 * math.pi * slot / SLOTS_PER_DAY)
    weekly = (-15.0 if dow >= 5 else 6.0) + 5.0 * math.sin(2.0 * math.pi * (dow * SLOTS_PER_DAY + slot) / (7 * SLOTS_PER_DAY))
    return base + daily + weekly


class FixedDshwCoreSignalTest(unittest.TestCase):
    def test_recovers_double_seasonal_signal_across_horizons(self) -> None:
        n_steps = 28 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda _ts, dt: _double_seasonal_signal(dt))
        model = FixedDshwForecaster(lookback_seconds=28 * DAY_SEC)
        for horizon in (900, 3600, 86_400, 7 * 86_400):
            req = ForecastRequest(origin_utc=as_of, horizon_seconds=horizon, target_quantile=0.5)
            fc = model.predict(ctx, req)
            assert fc is not None
            target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
            expected = _double_seasonal_signal(target_dt)
            self.assertAlmostEqual(fc.predicted_kw, expected, delta=0.5)
            self.assertEqual(fc.model_name, "fixed_dshw")
            self.assertEqual(fc.model_version, "1")

    def test_tracks_level_drift_and_signed_negative_load(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        shift_ts = T0 + 18 * DAY_SEC

        def signed_wave(ts: int, dt: datetime) -> float:
            base = -50.0 + (20.0 if ts >= shift_ts else 0.0)
            return _double_seasonal_signal(dt, base=base)

        ctx = _make_context(T0, n_steps, signed_wave)
        model = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        fc = model.predict(ctx, req)
        assert fc is not None
        target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
        expected = signed_wave(req.target_utc, target_dt)
        self.assertTrue(math.isfinite(fc.predicted_kw))
        self.assertAlmostEqual(fc.predicted_kw, expected, delta=2.0)

    def test_missing_tick_bridging_for_none_and_sparse_gaps(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        def gappy_wave(ts: int, dt: datetime) -> float | None:
            offset_h = (ts - T0) // 3600
            if offset_h in (200, 201, 350) or (as_of - 1800 < ts <= as_of):
                return None
            return _double_seasonal_signal(dt)

        ctx_dense = _make_context(T0, n_steps, gappy_wave, omit_none=False)
        ctx_sparse = _make_context(T0, n_steps, gappy_wave, omit_none=True)
        model = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC, max_staleness_seconds=3600)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        fc_dense = model.predict(ctx_dense, req)
        fc_sparse = model.predict(ctx_sparse, req)
        assert fc_dense is not None and fc_sparse is not None
        self.assertAlmostEqual(fc_dense.predicted_kw, fc_sparse.predicted_kw, places=9)
        target_dt = datetime.fromtimestamp(req.target_utc, timezone.utc)
        self.assertAlmostEqual(fc_dense.predicted_kw, _double_seasonal_signal(target_dt), delta=1.5)
        self.assertEqual(fc_dense.metadata_dict["staleness_seconds"], "1800")

    def test_dst_spring_forward_and_fall_back_alignment_nz(self) -> None:
        nz = ZoneInfo("Pacific/Auckland")
        transitions = (
            int(datetime(2025, 9, 10, 0, 0, tzinfo=timezone.utc).timestamp()),
            int(datetime(2025, 3, 20, 0, 0, tzinfo=timezone.utc).timestamp()),
        )
        model = FixedDshwForecaster(lookback_seconds=28 * DAY_SEC)
        for start_ts in transitions:
            n_steps = 24 * SLOTS_PER_DAY
            as_of = start_ts + (n_steps - 1) * INTERVAL_SECONDS
            ctx = _make_context(start_ts, n_steps, lambda _ts, dt: _double_seasonal_signal(dt), tz_name="Pacific/Auckland", ref=REF_NZ)
            req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
            fc = model.predict(ctx, req)
            assert fc is not None
            expected = _double_seasonal_signal(datetime.fromtimestamp(req.target_utc, nz))
            self.assertAlmostEqual(fc.predicted_kw, expected, delta=0.5)


class FixedDshwScalingAndAbstentionTest(unittest.TestCase):
    def test_active_entities_normalization_and_per_active_mean_passthrough(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        grow_ts = T0 + 15 * DAY_SEC

        def ent_fn(ts: int) -> int:
            return 20 if ts >= grow_ts else 10

        ctx_const = _make_context(T0, n_steps, lambda _ts, dt: 10.0 * _double_seasonal_signal(dt, base=50.0), entities_fn=lambda _ts: 10)
        ctx_grow = _make_context(T0, n_steps, lambda ts, dt: ent_fn(ts) * _double_seasonal_signal(dt, base=50.0), entities_fn=ent_fn)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        model_norm = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC, normalize_by_active_entities=True)
        model_raw = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC, normalize_by_active_entities=False)
        fc_const = model_norm.predict(ctx_const, req)
        fc_grow = model_norm.predict(ctx_grow, req)
        fc_raw = model_raw.predict(ctx_grow, req)
        assert fc_const is not None and fc_grow is not None and fc_raw is not None
        self.assertAlmostEqual(fc_grow.predicted_kw, 2.0 * fc_const.predicted_kw, delta=1e-6)
        self.assertGreater(abs(fc_raw.predicted_kw - 2.0 * fc_const.predicted_kw), 5.0)

        mean_ref = SeriesRef("heatpump", "per_active_mean")
        ctx_mean = _make_context(T0, n_steps, lambda _ts, dt: _double_seasonal_signal(dt, base=50.0), entities_fn=ent_fn, ref=mean_ref)
        fc_mean = model_norm.predict(ctx_mean, req)
        assert fc_mean is not None
        expected = _double_seasonal_signal(datetime.fromtimestamp(req.target_utc, timezone.utc), base=50.0)
        self.assertAlmostEqual(fc_mean.predicted_kw, expected, delta=0.5)

    def test_abstains_on_staleness_short_history_empty_and_too_few_residuals(self) -> None:
        model = FixedDshwForecaster()
        n_14d = 14 * SLOTS_PER_DAY
        as_of_14d = T0 + (n_14d - 1) * INTERVAL_SECONDS
        ctx_short = _make_context(T0, n_14d - 1, lambda _ts, dt: _double_seasonal_signal(dt))
        self.assertIsNone(model.predict(ctx_short, ForecastRequest(origin_utc=ctx_short.as_of_utc, horizon_seconds=3600)))

        ctx_exact = _make_context(T0, n_14d, lambda _ts, dt: _double_seasonal_signal(dt))
        self.assertIsNotNone(model.predict(ctx_exact, ForecastRequest(origin_utc=as_of_14d, horizon_seconds=3600)))

        ctx_empty = _make_context(T0, n_14d, lambda _ts, _dt: None)
        self.assertIsNone(model.predict(ctx_empty, ForecastRequest(origin_utc=as_of_14d, horizon_seconds=3600)))

        ctx_stale = _make_context(
            T0, n_14d, lambda ts, dt: None if ts > as_of_14d - 3900 else _double_seasonal_signal(dt),
        )
        self.assertIsNone(model.predict(ctx_stale, ForecastRequest(origin_utc=as_of_14d, horizon_seconds=3600)))

        ctx_edge_stale = _make_context(
            T0, n_14d, lambda ts, dt: None if ts > as_of_14d - 3600 else _double_seasonal_signal(dt),
        )
        self.assertIsNotNone(model.predict(ctx_edge_stale, ForecastRequest(origin_utc=as_of_14d, horizon_seconds=3600)))
        self.assertIsNone(model.predict(ctx_exact, ForecastRequest(origin_utc=as_of_14d, horizon_seconds=7 * DAY_SEC)))

    def test_zero_lookahead_and_input_validation(self) -> None:
        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda _ts, dt: _double_seasonal_signal(dt))
        model = FixedDshwForecaster(lookback_seconds=21 * DAY_SEC)
        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=as_of - INTERVAL_SECONDS, horizon_seconds=3600))
        with self.assertRaises(TypeError):
            model.predict("bad", ForecastRequest(origin_utc=as_of, horizon_seconds=3600))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            model.predict(ctx, "bad")  # type: ignore[arg-type]

        fc_shifted_origin = model.predict(ctx, ForecastRequest(origin_utc=as_of + 1800, horizon_seconds=1800, target_quantile=0.5))
        assert fc_shifted_origin is not None
        expected = _double_seasonal_signal(datetime.fromtimestamp(as_of + 3600, timezone.utc))
        self.assertAlmostEqual(fc_shifted_origin.predicted_kw, expected, delta=0.5)


class FixedDshwTailCalibrationTest(unittest.TestCase):
    def _build_noisy_series(self, n_days: int, seed: int) -> tuple[np.ndarray, int]:
        rng = np.random.default_rng(seed)
        n = n_days * SLOTS_PER_DAY
        vals = np.empty(n, dtype=np.float64)
        ar = 0.0
        for i in range(n):
            ts = T0 + i * INTERVAL_SECONDS
            dt = datetime.fromtimestamp(ts, timezone.utc)
            tod_vol = 2.5 if 7 <= dt.hour <= 19 else 0.5
            ar = 0.65 * ar + float(rng.standard_t(5)) * tod_vol
            vals[i] = _double_seasonal_signal(dt) + ar
        return vals, T0

    def test_quantile_monotonicity_tod_heteroscedasticity_and_tail_methods(self) -> None:
        vals, start_ts = self._build_noisy_series(35, seed=101)
        n = vals.size
        as_of = start_ts + (n - 1) * INTERVAL_SECONDS
        ctx = _make_context(start_ts, n, lambda ts, _dt: float(vals[(ts - start_ts) // INTERVAL_SECONDS]))
        for method in ("pwm_gpd", "conformal"):
            model = FixedDshwForecaster(tail_method=method)
            preds = [
                model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=q))
                for q in (0.5, 0.9, 0.99, 0.999)
            ]
            assert all(p is not None for p in preds)
            kw = [p.predicted_kw for p in preds if p is not None]
            self.assertLess(kw[0], kw[1])
            self.assertLess(kw[1], kw[2])
            self.assertLessEqual(kw[2], kw[3])

        model_gpd = FixedDshwForecaster(tail_method="pwm_gpd")
        day_origin = as_of - 12 * 3600
        day_n = (day_origin - start_ts) // INTERVAL_SECONDS + 1
        ctx_day = _make_context(start_ts, day_n, lambda ts, _dt: float(vals[(ts - start_ts) // INTERVAL_SECONDS]))
        fc_night = model_gpd.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        fc_day = model_gpd.predict(ctx_day, ForecastRequest(origin_utc=day_origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_night is not None and fc_day is not None
        self.assertGreater(float(fc_day.metadata_dict["tail_margin_kw"]), float(fc_night.metadata_dict["tail_margin_kw"]))

    def test_q999_coverage_and_pinball_beats_persistence(self) -> None:
        vals, start_ts = self._build_noisy_series(42, seed=202)
        dshw = FixedDshwForecaster()
        pers = PersistenceForecaster()
        h_steps = 12
        dshw_losses: list[float] = []
        pers_losses: list[float] = []
        hits = 0
        n_eval = 96
        base_orig_idx = 35 * SLOTS_PER_DAY
        for k in range(n_eval):
            idx = base_orig_idx + k * 12
            win_start_idx = idx - 35 * SLOTS_PER_DAY + 1
            win_start_ts = start_ts + win_start_idx * INTERVAL_SECONDS
            orig_ts = start_ts + idx * INTERVAL_SECONDS
            pts = tuple(
                HistoryPoint(start_ts + j * INTERVAL_SECONDS, float(vals[j]), 10)
                for j in range(win_start_idx, idx + 1)
            )
            ctx = ForecastContext(REF_HP, orig_ts, "UTC", SeriesHistory(REF_HP, win_start_ts, orig_ts, pts))
            req = ForecastRequest(origin_utc=orig_ts, horizon_seconds=3600, target_quantile=0.999)
            fc_d = dshw.predict(ctx, req)
            fc_p = pers.predict(ctx, req)
            assert fc_d is not None and fc_p is not None
            actual = float(vals[idx + h_steps])
            dshw_losses.append(pinball_loss(fc_d.predicted_kw, actual, quantile=0.999))
            pers_losses.append(pinball_loss(fc_p.predicted_kw, actual, quantile=0.999))
            if fc_d.predicted_kw >= actual:
                hits += 1
        self.assertLess(sum(dshw_losses) / n_eval, 0.25 * (sum(pers_losses) / n_eval))
        self.assertGreaterEqual(hits / n_eval, 0.95)

    def test_predict_latency_is_fast_on_cpu(self) -> None:
        vals, start_ts = self._build_noisy_series(35, seed=303)
        n = vals.size
        as_of = start_ts + (n - 1) * INTERVAL_SECONDS
        ctx = _make_context(start_ts, n, lambda ts, _dt: float(vals[(ts - start_ts) // INTERVAL_SECONDS]))
        model = FixedDshwForecaster()
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        t0 = time.perf_counter()
        fc = model.predict(ctx, req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert fc is not None
        self.assertLess(elapsed_ms, 250.0)


class FixedDshwConfigCodecAndRegistryTest(unittest.TestCase):
    def test_config_validation_rejects_invalid_values(self) -> None:
        bad_kwargs: tuple[dict[str, object], ...] = (
            {"lookback_seconds": 0},
            {"min_history_seconds": 40 * DAY_SEC},
            {"burn_in_seconds": 14 * DAY_SEC},
            {"max_staleness_seconds": 40 * DAY_SEC},
            {"alpha": 0.0},
            {"alpha": 1.0},
            {"beta": -0.01},
            {"beta": 1.0},
            {"phi": -0.1},
            {"phi": 1.0},
            {"delta_1": 1.0},
            {"delta_2": -0.1},
            {"weight_half_life_days": 0.0},
            {"min_calibration_samples": 0},
            {"normalize_by_active_entities": 1},
            {"tail_method": "gaussian"},
            {"tail_threshold_quantile": 0.5},
            {"tail_threshold_quantile": 0.995},
            {"max_gpd_shape": 0.0},
            {"max_gpd_shape": 0.6},
            {"unknown_param": 42},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FixedDshwForecaster(None, **kwargs)
        with self.assertRaises(TypeError):
            FixedDshwForecaster(config="not-a-config")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FixedDshwConfig.from_dict({"alpha": 0.15})

    def test_codec_round_trip_and_error_handling(self) -> None:
        model = FixedDshwForecaster(alpha=0.20, beta=0.02, phi=0.88, tail_method="conformal")
        codec = FixedDshwCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], "1")
        self.assertEqual(parsed["config"]["alpha"], 0.20)
        self.assertEqual(parsed["config"]["tail_method"], "conformal")

        reg = default_registry()
        store = InMemoryForecasterStore(reg)
        store.save(model, ArtifactProvenance("dshw-1", (REF_HP,), T0, 3600, 0.999, T0))
        loaded = store.load("dshw-1").forecaster
        self.assertIsInstance(loaded, FixedDshwForecaster)
        assert isinstance(loaded, FixedDshwForecaster)
        self.assertEqual(loaded.config, model.config)

        n_steps = 21 * SLOTS_PER_DAY
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda _ts, dt: _double_seasonal_signal(dt))
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(loaded.predict(ctx, req), model.predict(ctx, req))

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "bad-1", "fixed_dshw", "1", "99", (REF_HP,), T0, 3600, 0.999, HistorySpec(35 * DAY_SEC), T0, "0" * 64, 1,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        good_manifest = store.get_manifest("dshw-1")
        for corrupt in (b"[]", b'{"format_version":"2","config":{}}', b'{"format_version":"1","config":{}}'):
            with self.assertRaises(ValueError):
                codec.deserialize(corrupt, good_manifest)

    def test_default_registry_discovers_fixed_dshw(self) -> None:
        reg = default_registry()
        self.assertIn("fixed_dshw", reg.names)
        model = reg.create("fixed_dshw", {"alpha": 0.18, "delta_1": 0.12})
        self.assertIsInstance(model, Forecaster)
        self.assertIsInstance(model, FixedDshwForecaster)
        assert isinstance(model, FixedDshwForecaster)
        self.assertEqual(model.config.alpha, 0.18)
        self.assertEqual(model.config.delta_1, 0.12)
        with self.assertRaises(ValueError):
            reg.create("fixed_dshw", {"not_a_param": 1})


if __name__ == "__main__":
    unittest.main()
