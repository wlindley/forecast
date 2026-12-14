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
from forecasting.baselines.mstl_remainder import (
    MstlRemainderCodec,
    MstlRemainderConfig,
    MstlRemainderForecaster,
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
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
DAY_SEC = 86_400
REF = SeriesRef("heatpump", "fleet_total")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, datetime], float | None],
    *,
    tz_name: str = "UTC",
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF,
) -> ForecastContext:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(ts, datetime.fromtimestamp(ts, tz))
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = entities_fn(ts) if entities_fn is not None else 10
            pts.append(HistoryPoint(ts, float(val), ent))
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    return ForecastContext(ref, as_of, tz_name, SeriesHistory(ref, start_utc, as_of, tuple(pts)))


def _multi_seasonal_load(_ts: int, dt: datetime) -> float:
    tod_frac = (dt.hour * 60 + dt.minute) / 1440.0
    diurnal = 25.0 * math.sin(2.0 * math.pi * tod_frac)
    weekly = -18.0 if dt.weekday() >= 5 else 0.0
    if dt.weekday() >= 5 and 7 <= dt.hour < 10:
        weekly -= 10.0
    return 120.0 + diurnal + weekly


class MstlRemainderDecompositionTest(unittest.TestCase):
    def test_multi_seasonal_daily_and_weekly_separation(self) -> None:
        model = MstlRemainderForecaster(lookback_seconds=35 * DAY_SEC, normalize_by_active_entities=False)
        n_steps = 35 * 288
        mon_origin = int(datetime(2025, 12, 29, 7, 0, tzinfo=timezone.utc).timestamp())
        sat_origin = int(datetime(2025, 12, 27, 7, 0, tzinfo=timezone.utc).timestamp())
        ctx_mon = _make_context(mon_origin - (n_steps - 1) * INTERVAL_SECONDS, n_steps, _multi_seasonal_load)
        ctx_sat = _make_context(sat_origin - (n_steps - 1) * INTERVAL_SECONDS, n_steps, _multi_seasonal_load)

        fc_mon = model.predict(ctx_mon, ForecastRequest(origin_utc=mon_origin, horizon_seconds=3600, target_quantile=0.5))
        fc_sat = model.predict(ctx_sat, ForecastRequest(origin_utc=sat_origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_mon is not None and fc_sat is not None
        expected_mon = _multi_seasonal_load(mon_origin + 3600, datetime.fromtimestamp(mon_origin + 3600, timezone.utc))
        expected_sat = _multi_seasonal_load(sat_origin + 3600, datetime.fromtimestamp(sat_origin + 3600, timezone.utc))
        self.assertAlmostEqual(fc_mon.predicted_kw, expected_mon, delta=1.5)
        self.assertAlmostEqual(fc_sat.predicted_kw, expected_sat, delta=1.5)
        self.assertGreater(float(fc_mon.metadata_dict["diurnal_kw"]), 15.0)
        self.assertAlmostEqual(float(fc_mon.metadata_dict["weekly_kw"]), 0.0, delta=1.0)
        self.assertAlmostEqual(float(fc_sat.metadata_dict["weekly_kw"]), -28.0, delta=1.5)

    def test_ar1_remainder_decay_and_trend_tracking(self) -> None:
        n_steps = 28 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        model = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, phi=0.92, normalize_by_active_entities=False)

        def shocked(ts: int, dt: datetime) -> float:
            base = 100.0 + 20.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0)
            return base + 30.0 if ts == as_of else base

        ctx = _make_context(T0, n_steps, shocked)
        fc_5m = model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=300, target_quantile=0.5))
        fc_1h = model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5))
        fc_6h = model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=21_600, target_quantile=0.5))
        assert fc_5m is not None and fc_1h is not None and fc_6h is not None
        ar_5m = float(fc_5m.metadata_dict["ar_remainder_kw"])
        ar_1h = float(fc_1h.metadata_dict["ar_remainder_kw"])
        ar_6h = float(fc_6h.metadata_dict["ar_remainder_kw"])
        self.assertAlmostEqual(ar_5m, 30.0 * (0.92**1), delta=1.0)
        self.assertAlmostEqual(ar_1h, 30.0 * (0.92**12), delta=1.0)
        self.assertAlmostEqual(ar_6h, 30.0 * (0.92**72), delta=0.5)

        def step_regime(ts: int, dt: datetime) -> float:
            base = 100.0 + 15.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0)
            return base + 50.0 if ts > as_of - 2 * DAY_SEC else base

        ctx_regime = _make_context(T0, n_steps, step_regime)
        fc_regime = model.predict(ctx_regime, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5))
        assert fc_regime is not None
        self.assertAlmostEqual(float(fc_regime.metadata_dict["trend_kw"]), 150.0, delta=2.0)

    def test_outlier_and_glitch_resistance(self) -> None:
        n_steps = 28 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        glitch_steps = {n_steps - 7, n_steps - 50, n_steps - 300, n_steps - 1000, n_steps - 3000}

        def clean_fn(_ts: int, dt: datetime) -> float:
            return _multi_seasonal_load(_ts, dt)

        def glitch_fn(ts: int, dt: datetime) -> float:
            idx = (ts - T0) // INTERVAL_SECONDS
            base = clean_fn(ts, dt)
            if idx in glitch_steps:
                return base + (800.0 if idx % 2 == 0 else -600.0)
            return base

        model = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, normalize_by_active_entities=False)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        fc_clean = model.predict(_make_context(T0, n_steps, clean_fn), req)
        fc_glitch = model.predict(_make_context(T0, n_steps, glitch_fn), req)
        assert fc_clean is not None and fc_glitch is not None
        self.assertAlmostEqual(fc_glitch.predicted_kw, fc_clean.predicted_kw, delta=1.0)
        self.assertAlmostEqual(
            float(fc_glitch.metadata_dict["trend_kw"]), float(fc_clean.metadata_dict["trend_kw"]), delta=1.0
        )

    def test_dst_transitions_preserve_local_cycles(self) -> None:
        model = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, normalize_by_active_entities=False)
        cases = (
            ("Pacific/Auckland", datetime(2025, 9, 27, 13, 30, tzinfo=timezone.utc)),
            ("Pacific/Auckland", datetime(2026, 4, 4, 13, 30, tzinfo=timezone.utc)),
            ("America/Los_Angeles", datetime(2026, 3, 8, 9, 30, tzinfo=timezone.utc)),
            ("America/Los_Angeles", datetime(2025, 11, 2, 8, 30, tzinfo=timezone.utc)),
        )
        n_steps = 28 * 288
        for tz_name, origin_dt in cases:
            with self.subTest(tz=tz_name, origin=origin_dt.isoformat()):
                origin = int(origin_dt.timestamp())
                ctx = _make_context(
                    origin - (n_steps - 1) * INTERVAL_SECONDS,
                    n_steps,
                    _multi_seasonal_load,
                    tz_name=tz_name,
                    ref=SeriesRef("nz_emi", "total", "NZ"),
                )
                fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
                assert fc is not None
                target_dt = datetime.fromtimestamp(origin + 3600, ZoneInfo(tz_name))
                expected = _multi_seasonal_load(origin + 3600, target_dt)
                self.assertAlmostEqual(fc.predicted_kw, expected, delta=2.0)

    def test_active_entities_scaling_and_signed_loads(self) -> None:
        n_steps = 28 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        step_ts = as_of - 3600

        def entities(ts: int) -> int:
            return 10 if ts < step_ts else 20

        def per_unit(dt: datetime) -> float:
            return 5.0 + 1.5 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0)

        ctx_step = _make_context(T0, n_steps, lambda ts, dt: per_unit(dt) * entities(ts), entities_fn=entities)
        ctx_1x = _make_context(T0, n_steps, lambda _ts, dt: per_unit(dt) * 10, entities_fn=lambda _ts: 10)
        ctx_2x = _make_context(T0, n_steps, lambda _ts, dt: per_unit(dt) * 20, entities_fn=lambda _ts: 20)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        norm_model = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, normalize_by_active_entities=True)
        raw_model = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, normalize_by_active_entities=False)
        fc_1x = norm_model.predict(ctx_1x, req)
        fc_2x = norm_model.predict(ctx_2x, req)
        fc_norm = norm_model.predict(ctx_step, req)
        fc_raw = raw_model.predict(ctx_step, req)
        assert fc_1x is not None and fc_2x is not None and fc_norm is not None and fc_raw is not None
        target_dt = datetime.fromtimestamp(as_of + 3600, timezone.utc)
        expected = per_unit(target_dt) * 20
        self.assertAlmostEqual(fc_2x.predicted_kw, 2.0 * fc_1x.predicted_kw, places=6)
        self.assertAlmostEqual(fc_norm.predicted_kw, expected, delta=0.5)
        self.assertGreater(abs(fc_raw.predicted_kw - expected), 20.0)

        ctx_neg = _make_context(
            T0, n_steps, lambda _ts, dt: -40.0 + 12.0 * math.cos(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0)
        )
        fc_neg = raw_model.predict(ctx_neg, req)
        assert fc_neg is not None
        expected_neg = -40.0 + 12.0 * math.cos(2.0 * math.pi * (target_dt.hour * 60 + target_dt.minute) / 1440.0)
        self.assertAlmostEqual(fc_neg.predicted_kw, expected_neg, delta=0.5)

        ctx_zero = _make_context(T0, n_steps, lambda _ts, _dt: 0.0)
        fc_zero = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC).predict(
            ctx_zero, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        )
        assert fc_zero is not None
        self.assertAlmostEqual(fc_zero.predicted_kw, 0.0, places=6)


class MstlRemainderCalibrationAndContractTest(unittest.TestCase):
    def test_q999_calibration_heteroskedasticity_recency_and_beats_persistence(self) -> None:
        rng = np.random.default_rng(42)
        n_total = 42 * 288
        slots = np.arange(n_total) % 288
        dows = ((T0 // DAY_SEC + np.arange(n_total) // 288) + 3) % 7
        is_peak = (slots >= 17 * 12) & (slots < 21 * 12)
        sigma = np.where(is_peak, 8.0, 2.0)
        innov = rng.standard_t(df=4, size=n_total) * sigma * math.sqrt(1.0 - 0.92**2)
        rem = np.zeros(n_total, dtype=np.float64)
        for i in range(1, n_total):
            rem[i] = 0.92 * rem[i - 1] + innov[i]
        loads = 120.0 + 25.0 * np.sin(2.0 * np.pi * slots / 288.0) - 15.0 * (dows >= 5) + rem
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, float(loads[i]), 1) for i in range(n_total))

        model = MstlRemainderForecaster(normalize_by_active_entities=False)
        pers = PersistenceForecaster()
        lb_steps = model.config.lookback_seconds // INTERVAL_SECONDS
        h_steps = 12
        hits, m_losses, p_losses = 0, [], []
        for idx in range(lb_steps, n_total - h_steps, 24):
            win = pts[idx - lb_steps + 1 : idx + 1]
            as_of = win[-1].timestamp_utc
            ctx = ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, win[0].timestamp_utc, as_of, win))
            req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
            fc_m = model.predict(ctx, req)
            fc_p = pers.predict(ctx, req)
            assert fc_m is not None and fc_p is not None
            actual = float(loads[idx + h_steps])
            if fc_m.predicted_kw >= actual:
                hits += 1
            m_losses.append(pinball_loss(fc_m.predicted_kw, actual, quantile=0.999))
            p_losses.append(pinball_loss(fc_p.predicted_kw, actual, quantile=0.999))
        self.assertGreaterEqual(hits / len(m_losses), 0.97)
        self.assertLess(sum(m_losses), sum(p_losses))

        peak_idx = lb_steps + 18 * 12
        quiet_idx = lb_steps + 2 * 12
        w_peak = pts[peak_idx - lb_steps + 1 : peak_idx + 1]
        w_quiet = pts[quiet_idx - lb_steps + 1 : quiet_idx + 1]
        ctx_peak = ForecastContext(REF, w_peak[-1].timestamp_utc, "UTC", SeriesHistory(REF, w_peak[0].timestamp_utc, w_peak[-1].timestamp_utc, w_peak))
        ctx_quiet = ForecastContext(REF, w_quiet[-1].timestamp_utc, "UTC", SeriesHistory(REF, w_quiet[0].timestamp_utc, w_quiet[-1].timestamp_utc, w_quiet))
        fc_50 = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.5))
        fc_90 = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.9))
        fc_999_p = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        fc_999_q = model.predict(ctx_quiet, ForecastRequest(origin_utc=ctx_quiet.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_90 is not None and fc_999_p is not None and fc_999_q is not None
        self.assertLess(fc_50.predicted_kw, fc_90.predicted_kw)
        self.assertLess(fc_90.predicted_kw, fc_999_p.predicted_kw)
        self.assertGreater(
            float(fc_999_p.metadata_dict["conformal_margin_kw"]),
            float(fc_999_q.metadata_dict["conformal_margin_kw"]) * 2.0,
        )

        shift_rng = np.random.default_rng(7)
        shift_n = 28 * 288
        shift_noise = np.concatenate((shift_rng.normal(0.0, 1.0, 25 * 288), shift_rng.normal(0.0, 8.0, 3 * 288)))
        shift_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, float(100.0 + shift_noise[i]), 1) for i in range(shift_n))
        ctx_shift = ForecastContext(REF, shift_pts[-1].timestamp_utc, "UTC", SeriesHistory(REF, T0, shift_pts[-1].timestamp_utc, shift_pts))
        req_90 = ForecastRequest(origin_utc=ctx_shift.as_of_utc, horizon_seconds=3600, target_quantile=0.9)
        fc_fast = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, weight_half_life_seconds=2 * DAY_SEC, normalize_by_active_entities=False).predict(ctx_shift, req_90)
        fc_slow = MstlRemainderForecaster(lookback_seconds=28 * DAY_SEC, weight_half_life_seconds=90 * DAY_SEC, normalize_by_active_entities=False).predict(ctx_shift, req_90)
        assert fc_fast is not None and fc_slow is not None
        self.assertGreater(float(fc_fast.metadata_dict["conformal_margin_kw"]), float(fc_slow.metadata_dict["conformal_margin_kw"]))

    def test_missingness_staleness_lookahead_and_abstention(self) -> None:
        model = MstlRemainderForecaster(lookback_seconds=14 * DAY_SEC, max_staleness_seconds=3600, min_calibration_samples=24)
        n_steps = 14 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        future_ctx = ForecastContext(REF, as_of + 300, "UTC", SeriesHistory(REF, as_of + 300, as_of + 300, ()))
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=as_of))

        ctx_gappy = _make_context(
            T0,
            n_steps,
            lambda ts, dt: None
            if (ts > as_of - 3600 or ((ts - T0) // INTERVAL_SECONDS) % 5 == 0)
            else 100.0 + 10.0 * math.sin(2.0 * math.pi * dt.hour / 24.0),
        )
        fc_boundary = model.predict(ctx_gappy, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        assert fc_boundary is not None
        self.assertEqual(fc_boundary.metadata_dict["staleness_seconds"], "3600")
        self.assertTrue(math.isfinite(fc_boundary.predicted_kw))

        self.assertIsNone(model.predict(ctx_gappy, ForecastRequest(origin_utc=as_of + 300, horizon_seconds=3600)))
        self.assertIsNone(model.predict(ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, as_of + 300, as_of, ())), ForecastRequest(origin_utc=as_of)))
        self.assertIsNone(model.predict(ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, as_of, as_of, (HistoryPoint(as_of, None, 0),))), ForecastRequest(origin_utc=as_of)))

        short_ctx = _make_context(T0, 36, lambda _ts, _dt: 100.0)
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(origin_utc=short_ctx.as_of_utc, horizon_seconds=3600)))
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(origin_utc=short_ctx.as_of_utc, horizon_seconds=2 * DAY_SEC)))

        ctx_hole = _make_context(
            T0,
            7 * 288,
            lambda _ts, dt: None if (dt.hour == 3 and dt.minute == 0) else 100.0 + 15.0 * math.sin(2.0 * math.pi * dt.hour / 24.0),
        )
        fc_hole = model.predict(ctx_hole, ForecastRequest(origin_utc=ctx_hole.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc_hole is not None and math.isfinite(fc_hole.predicted_kw)

        sparse_ctx = ForecastContext(
            REF,
            T0 + 3 * DAY_SEC,
            "UTC",
            SeriesHistory(
                REF,
                T0,
                T0 + 3 * DAY_SEC,
                tuple(HistoryPoint(T0 + i * 1800, 90.0 + (i % 7), 2) for i in range(3 * 48 + 1)),
            ),
        )
        sparse_model = MstlRemainderForecaster(
            lookback_seconds=3 * DAY_SEC, trend_window_seconds=1800, calibration_stride_seconds=1800, min_calibration_samples=4
        )
        fc_sparse = sparse_model.predict(sparse_ctx, ForecastRequest(origin_utc=sparse_ctx.as_of_utc, horizon_seconds=1800, target_quantile=0.9))
        assert fc_sparse is not None and math.isfinite(fc_sparse.predicted_kw)

        rng = np.random.default_rng(19)
        day1_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, 100.0 + 15.0 * math.sin(2.0 * math.pi * i / 288.0) + float(rng.normal(0.0, 4.0)), 1)
            for i in range(288)
        )
        ctx_1d = ForecastContext(REF, day1_pts[-1].timestamp_utc, "UTC", SeriesHistory(REF, T0, day1_pts[-1].timestamp_utc, day1_pts))
        fc_1d_50 = MstlRemainderForecaster(normalize_by_active_entities=False).predict(
            ctx_1d, ForecastRequest(origin_utc=ctx_1d.as_of_utc, horizon_seconds=3600, target_quantile=0.5)
        )
        fc_1d_999 = MstlRemainderForecaster(normalize_by_active_entities=False).predict(
            ctx_1d, ForecastRequest(origin_utc=ctx_1d.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        )
        assert fc_1d_50 is not None and fc_1d_999 is not None
        self.assertGreater(fc_1d_999.predicted_kw, fc_1d_50.predicted_kw)
        self.assertGreater(float(fc_1d_999.metadata_dict["conformal_margin_kw"]), 5.0)

    def test_codec_roundtrip_validation_registry_and_cpu_latency(self) -> None:
        cfg = MstlRemainderConfig(
            lookback_seconds=28 * DAY_SEC,
            max_staleness_seconds=1800,
            normalize_by_active_entities=False,
            trend_window_seconds=7 * DAY_SEC,
            polish_iterations=2,
            weekly_coarse_seconds=7200,
            phi=0.88,
            calibration_stride_seconds=3600,
            weight_half_life_seconds=7 * DAY_SEC,
            min_calibration_samples=12,
        )
        model = MstlRemainderForecaster(config=cfg)
        self.assertIsInstance(model, Forecaster)
        codec = MstlRemainderCodec()
        self.assertIsInstance(codec, ForecasterCodec)

        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], codec.format_version)
        self.assertEqual(parsed["config"], cfg.to_dict())

        store = InMemoryForecasterStore(default_registry())
        manifest = store.save(model, ArtifactProvenance("mstl-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("mstl-1").forecaster
        assert isinstance(loaded, MstlRemainderForecaster)
        self.assertEqual(loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = replace(manifest, format_version="99")
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_payload in (
            b"[]",
            b"{}",
            json.dumps({"format_version": "2", "config": cfg.to_dict()}).encode("utf-8"),
            json.dumps({"format_version": "1", "config": {**cfg.to_dict(), "extra": 1}}).encode("utf-8"),
            json.dumps({"format_version": "1", "config": "not_a_dict"}).encode("utf-8"),
            json.dumps({"format_version": "1", "config": {"phi": 0.9}}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)
        with self.assertRaises(ValueError):
            MstlRemainderConfig.from_dict("not_a_mapping")  # type: ignore[arg-type]

        bad_kwargs: tuple[dict[str, object], ...] = (
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": True},
            {"lookback_seconds": 3600, "max_staleness_seconds": 7200},
            {"normalize_by_active_entities": 1},
            {"trend_window_seconds": 300},
            {"lookback_seconds": 3600, "trend_window_seconds": 7200},
            {"polish_iterations": 0},
            {"polish_iterations": 11},
            {"weekly_coarse_seconds": 4500},
            {"phi": -0.1},
            {"phi": 1.0},
            {"phi": float("nan")},
            {"calibration_stride_seconds": 100},
            {"weight_half_life_seconds": 0},
            {"min_calibration_samples": 0},
            {"unknown_key": 42},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MstlRemainderForecaster(None, **kwargs)
        with self.assertRaises(TypeError):
            MstlRemainderForecaster(config="bad")  # type: ignore[arg-type]

        n_full = 35 * 288
        dst_origin = int(datetime(2026, 4, 10, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland")).astimezone(timezone.utc).timestamp())
        ctx_full = _make_context(
            dst_origin - (n_full - 1) * INTERVAL_SECONDS, n_full, _multi_seasonal_load, tz_name="Pacific/Auckland"
        )
        req = ForecastRequest(origin_utc=ctx_full.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(loaded.predict(ctx_full, req), model.predict(ctx_full, req))

        default_model = MstlRemainderForecaster()
        self.assertIsNotNone(default_model.predict(ctx_full, req))
        timings_ms: list[float] = []
        for _ in range(15):
            t_start = time.perf_counter()
            fc = default_model.predict(ctx_full, req)
            timings_ms.append((time.perf_counter() - t_start) * 1000.0)
            self.assertIsNotNone(fc)
        self.assertLess(sorted(timings_ms)[len(timings_ms) // 2], 50.0)

        reg_model = default_registry().create("mstl_remainder", {"phi": 0.9, "polish_iterations": 2})
        assert isinstance(reg_model, MstlRemainderForecaster)
        self.assertEqual(reg_model.config.phi, 0.9)
        self.assertEqual(reg_model.config.polish_iterations, 2)


if __name__ == "__main__":
    unittest.main()
