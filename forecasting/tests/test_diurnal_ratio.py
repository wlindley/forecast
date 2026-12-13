"""Boundary and property tests for `forecasting.baselines.diurnal_ratio`."""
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
from forecasting.baselines.diurnal_ratio import (
    DiurnalRatioCodec,
    DiurnalRatioConfig,
    DiurnalRatioForecaster,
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

T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (Monday)
DAY_SEC = 86400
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


class DiurnalRatioCoreBehaviorTest(unittest.TestCase):
    def test_multiplicative_scaling_clamping_and_horizon_damping(self) -> None:
        # Pure deterministic diurnal wave across 21 days so conformal residuals are ~0.
        n_steps = 21 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        def wave(ts: int, dt: datetime, mult_last_hour: float) -> float:
            slot = (dt.hour * 60 + dt.minute) // 5
            base = 100.0 + 20.0 * math.sin(2.0 * math.pi * slot / 288.0)
            return base * mult_last_hour if ts > as_of - 3600 else base

        # 2x pre-origin regime shift -> factor = 2.0 ** gamma(h)
        ctx_2x = _make_context(T0, n_steps, lambda ts, dt: wave(ts, dt, 2.0))
        model = DiurnalRatioForecaster(
            lookback_seconds=21 * DAY_SEC,
            calibration_window_seconds=14 * DAY_SEC,
            damping_half_life_seconds=10800,
        )
        fc_5m = model.predict(ctx_2x, ForecastRequest(origin_utc=as_of, horizon_seconds=300, target_quantile=0.5))
        fc_1h = model.predict(ctx_2x, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5))
        fc_3h = model.predict(ctx_2x, ForecastRequest(origin_utc=as_of, horizon_seconds=10800, target_quantile=0.5))
        assert fc_5m is not None and fc_1h is not None and fc_3h is not None
        self.assertEqual(fc_1h.metadata_dict["mode"], "multiplicative")
        f_5m = float(fc_5m.metadata_dict["regime_factor"])
        f_1h = float(fc_1h.metadata_dict["regime_factor"])
        f_3h = float(fc_3h.metadata_dict["regime_factor"])
        self.assertAlmostEqual(f_3h, 2.0 ** 0.5, places=4)
        self.assertAlmostEqual(f_1h, 2.0 ** (0.5 ** (3600 / 10800)), places=4)
        self.assertGreater(f_5m, f_1h)
        self.assertGreater(f_1h, f_3h)

        # Extreme 10x and 0.05x spikes must clamp at [min_ratio=0.25, max_ratio=4.0].
        ctx_hi = _make_context(T0, n_steps, lambda ts, dt: wave(ts, dt, 10.0))
        ctx_lo = _make_context(T0, n_steps, lambda ts, dt: wave(ts, dt, 0.05))
        fc_hi = model.predict(ctx_hi, ForecastRequest(origin_utc=as_of, horizon_seconds=10800, target_quantile=0.5))
        fc_lo = model.predict(ctx_lo, ForecastRequest(origin_utc=as_of, horizon_seconds=10800, target_quantile=0.5))
        assert fc_hi is not None and fc_lo is not None
        self.assertAlmostEqual(float(fc_hi.metadata_dict["regime_factor"]), 4.0 ** 0.5, places=4)
        self.assertAlmostEqual(float(fc_lo.metadata_dict["regime_factor"]), 0.25 ** 0.5, places=4)

    def test_signed_and_zero_load_triggers_additive_fallback(self) -> None:
        n_steps = 21 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        # Net solar export: strongly negative diurnal curve with +15 kW pre-origin shift.
        ctx_neg = _make_context(
            T0, n_steps,
            lambda ts, dt: (-40.0 + 10.0 * math.cos(2.0 * math.pi * dt.hour / 24.0)) + (15.0 if ts > as_of - 3600 else 0.0),
        )
        model = DiurnalRatioForecaster(
            lookback_seconds=21 * DAY_SEC,
            calibration_window_seconds=14 * DAY_SEC,
            damping_half_life_seconds=10800,
        )
        fc = model.predict(ctx_neg, ForecastRequest(origin_utc=as_of, horizon_seconds=10800, target_quantile=0.5))
        assert fc is not None
        self.assertEqual(fc.metadata_dict["mode"], "additive")
        # At h == half_life, gamma == 0.5 -> regime_shift == +15 / 10 entities * 0.5 = +0.75 per entity.
        self.assertAlmostEqual(float(fc.metadata_dict["regime_shift"]), 0.75, places=4)
        self.assertTrue(math.isfinite(fc.predicted_kw))

        # Exact zero series never divides by zero and predicts 0.0.
        ctx_zero = _make_context(T0, n_steps, lambda _ts, _dt: 0.0)
        fc_zero = model.predict(ctx_zero, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        assert fc_zero is not None
        self.assertEqual(fc_zero.metadata_dict["mode"], "additive")
        self.assertAlmostEqual(fc_zero.predicted_kw, 0.0, places=6)

    def test_weekday_weekend_split_in_local_timezone(self) -> None:
        # 28 days starting Monday 2025-12-01 UTC -> 20 weekdays (~200 kW) and 8 weekend days (~80 kW).
        model = DiurnalRatioForecaster(
            lookback_seconds=28 * DAY_SEC,
            calibration_window_seconds=21 * DAY_SEC,
            damping_half_life_seconds=3600,
        )
        def load_fn(_ts: int, dt: datetime) -> float:
            return 80.0 if dt.weekday() >= 5 else 200.0

        # Target on Monday noon UTC vs Saturday noon UTC (same history length = 28 days).
        mon_origin = int(datetime(2025, 12, 29, 11, 0, tzinfo=timezone.utc).timestamp())
        sat_origin = int(datetime(2025, 12, 27, 11, 0, tzinfo=timezone.utc).timestamp())
        ctx_mon = _make_context(mon_origin - (28 * 288 - 1) * INTERVAL_SECONDS, 28 * 288, load_fn)
        ctx_sat = _make_context(sat_origin - (28 * 288 - 1) * INTERVAL_SECONDS, 28 * 288, load_fn)
        fc_mon = model.predict(ctx_mon, ForecastRequest(origin_utc=mon_origin, horizon_seconds=3600, target_quantile=0.5))
        fc_sat = model.predict(ctx_sat, ForecastRequest(origin_utc=sat_origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_mon is not None and fc_sat is not None
        self.assertAlmostEqual(fc_mon.predicted_kw, 200.0, delta=2.0)
        self.assertAlmostEqual(fc_sat.predicted_kw, 80.0, delta=2.0)

    def test_pacific_auckland_dst_spring_forward_and_fall_back(self) -> None:
        # NZ spring-forward: 2025-09-28 02:00 NZST -> 03:00 NZDT (23h day, 02:00-02:55 skipped).
        # NZ fall-back: 2026-04-05 03:00 NZDT -> 02:00 NZST (25h day, 02:00-02:55 repeated).
        model = DiurnalRatioForecaster(lookback_seconds=21 * DAY_SEC, calibration_window_seconds=14 * DAY_SEC)
        for origin_dt in (
            datetime(2025, 9, 27, 13, 30, tzinfo=timezone.utc),  # 01:30 NZST -> target 03:30 NZDT (crosses spring-forward)
            datetime(2026, 4, 4, 13, 30, tzinfo=timezone.utc),   # 02:30 NZDT -> target 02:30 NZST (crosses fall-back fold)
        ):
            origin = int(origin_dt.timestamp())
            n_steps = 21 * 288
            ctx = _make_context(
                origin - (n_steps - 1) * INTERVAL_SECONDS,
                n_steps,
                lambda _ts, dt: 120.0 + 30.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0),
                tz_name="Pacific/Auckland",
                ref=SeriesRef("nz_emi", "total", "NZ"),
            )
            fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
            assert fc is not None
            target_dt = datetime.fromtimestamp(origin + 3600, ZoneInfo("Pacific/Auckland"))
            expected = 120.0 + 30.0 * math.sin(2.0 * math.pi * (target_dt.hour * 60 + target_dt.minute) / 1440.0)
            self.assertAlmostEqual(fc.predicted_kw, expected, delta=1.5)

    def test_active_entities_normalization_eliminates_fleet_size_drift(self) -> None:
        # Constant 5 kW/entity diurnal wave while active_entities jumps from 10 to 20 halfway through.
        n_steps = 21 * 288
        mid_ts = T0 + 10 * DAY_SEC
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        def entities(ts: int) -> int:
            return 10 if ts < mid_ts else 20

        def fleet_load(ts: int, dt: datetime) -> float:
            per_entity = 5.0 + 1.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0)
            return per_entity * entities(ts)

        ctx = _make_context(T0, n_steps, fleet_load, entities_fn=entities)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5)
        norm_model = DiurnalRatioForecaster(
            DiurnalRatioConfig(lookback_seconds=21 * DAY_SEC, calibration_window_seconds=14 * DAY_SEC, normalize_by_active_entities=True)
        )
        raw_model = DiurnalRatioForecaster(
            DiurnalRatioConfig(lookback_seconds=21 * DAY_SEC, calibration_window_seconds=14 * DAY_SEC, normalize_by_active_entities=False)
        )
        fc_norm = norm_model.predict(ctx, req)
        fc_raw = raw_model.predict(ctx, req)
        assert fc_norm is not None and fc_raw is not None
        target_dt = datetime.fromtimestamp(as_of + 3600, timezone.utc)
        true_kw = (5.0 + 1.0 * math.sin(2.0 * math.pi * (target_dt.hour * 60 + target_dt.minute) / 1440.0)) * 20
        self.assertAlmostEqual(fc_norm.predicted_kw, true_kw, delta=0.5)
        self.assertGreater(abs(fc_raw.predicted_kw - true_kw), 5.0)


class DiurnalRatioCalibrationAndContractTest(unittest.TestCase):
    def test_weighted_conformal_coverage_heteroskedastic_monotonicity_and_recency(self) -> None:
        rng = np.random.default_rng(42)
        total_days = 40
        n_total = total_days * 288
        slots = np.arange(n_total) % 288
        # Heteroskedastic heavy-tailed noise: 5x larger spread in evening peak (17:00-21:00) than overnight (01:00-05:00).
        is_peak = (slots >= 17 * 12) & (slots < 21 * 12)
        scale = np.where(is_peak, 10.0, 2.0)
        noise = rng.standard_t(df=4, size=n_total) * scale
        base = 120.0 + 30.0 * np.sin(2.0 * np.pi * slots / 288.0)
        loads = base + noise
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, float(loads[i]), 1) for i in range(n_total))

        model = DiurnalRatioForecaster(normalize_by_active_entities=False)
        lookback_steps = model.config.lookback_seconds // INTERVAL_SECONDS
        h_steps = 12
        # Evaluate 60 out-of-sample hourly origins over the last 5 days at q=0.999.
        hits = 0
        eval_indices = range(lookback_steps, n_total - h_steps, 24)
        for idx in eval_indices:
            win = pts[idx - lookback_steps + 1 : idx + 1]
            as_of = win[-1].timestamp_utc
            ctx = ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, win[0].timestamp_utc, as_of, win))
            fc = model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
            assert fc is not None
            if loads[idx + h_steps] <= fc.predicted_kw:
                hits += 1
        coverage = hits / len(eval_indices)
        self.assertGreaterEqual(coverage, 0.96)

        # Quantile monotonicity and heteroskedastic sigma_tod scaling (evening margin > overnight margin).
        peak_idx = lookback_steps + 18 * 12  # origin 18:00 -> target 19:00 (peak)
        quiet_idx = lookback_steps + 2 * 12  # origin 02:00 -> target 03:00 (quiet)
        win_peak = pts[peak_idx - lookback_steps + 1 : peak_idx + 1]
        win_quiet = pts[quiet_idx - lookback_steps + 1 : quiet_idx + 1]
        ctx_peak = ForecastContext(REF, win_peak[-1].timestamp_utc, "UTC", SeriesHistory(REF, win_peak[0].timestamp_utc, win_peak[-1].timestamp_utc, win_peak))
        ctx_quiet = ForecastContext(REF, win_quiet[-1].timestamp_utc, "UTC", SeriesHistory(REF, win_quiet[0].timestamp_utc, win_quiet[-1].timestamp_utc, win_quiet))
        fc_50 = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.5))
        fc_90 = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.9))
        fc_999_peak = model.predict(ctx_peak, ForecastRequest(origin_utc=ctx_peak.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        fc_999_quiet = model.predict(ctx_quiet, ForecastRequest(origin_utc=ctx_quiet.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_90 is not None and fc_999_peak is not None and fc_999_quiet is not None
        self.assertLess(fc_50.predicted_kw, fc_90.predicted_kw)
        self.assertLess(fc_90.predicted_kw, fc_999_peak.predicted_kw)
        self.assertGreater(
            float(fc_999_peak.metadata_dict["conformal_margin_kw"]),
            float(fc_999_quiet.metadata_dict["conformal_margin_kw"]) * 2.0,
        )

        # Recency weighting: shorter half-life yields a larger upper margin right after a recent volatility jump.
        n_shift = 28 * 288
        shift_rng = np.random.default_rng(7)
        shift_noise = np.concatenate((shift_rng.normal(0.0, 1.0, 25 * 288), shift_rng.normal(0.0, 8.0, 3 * 288)))
        shift_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, float(100.0 + shift_noise[i]), 1) for i in range(n_shift))
        shift_as_of = shift_pts[-1].timestamp_utc
        ctx_shift = ForecastContext(REF, shift_as_of, "UTC", SeriesHistory(REF, T0, shift_as_of, shift_pts))
        req_90 = ForecastRequest(origin_utc=shift_as_of, horizon_seconds=3600, target_quantile=0.9)
        fast_m = DiurnalRatioForecaster(lookback_seconds=28 * DAY_SEC, calibration_window_seconds=21 * DAY_SEC, weight_half_life_seconds=2 * DAY_SEC, normalize_by_active_entities=False)
        slow_m = DiurnalRatioForecaster(lookback_seconds=28 * DAY_SEC, calibration_window_seconds=21 * DAY_SEC, weight_half_life_seconds=90 * DAY_SEC, normalize_by_active_entities=False)
        fc_fast = fast_m.predict(ctx_shift, req_90)
        fc_slow = slow_m.predict(ctx_shift, req_90)
        assert fc_fast is not None and fc_slow is not None
        self.assertGreater(float(fc_fast.metadata_dict["conformal_margin_kw"]), float(fc_slow.metadata_dict["conformal_margin_kw"]))

    def test_zero_lookahead_abstention_staleness_and_missing_gaps(self) -> None:
        model = DiurnalRatioForecaster(lookback_seconds=14 * DAY_SEC, max_staleness_seconds=3600, ratio_window_seconds=1800, calibration_window_seconds=7 * DAY_SEC)
        n_steps = 14 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        # Lookahead violation raises ValueError.
        future_ctx = ForecastContext(REF, as_of + 300, "UTC", SeriesHistory(REF, as_of + 300, as_of + 300, ()))
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=as_of))

        # Interior missing gaps (every 5th tick missing) + exact boundary staleness (3600s > ratio_window 1800s).
        ctx_gappy = _make_context(
            T0, n_steps,
            lambda ts, dt: None if (ts > as_of - 3600 or ((ts - T0) // INTERVAL_SECONDS) % 5 == 0) else 100.0 + 10.0 * math.sin(2.0 * math.pi * dt.hour / 24.0),
        )
        fc_boundary = model.predict(ctx_gappy, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        assert fc_boundary is not None
        self.assertEqual(fc_boundary.metadata_dict["staleness_seconds"], "3600")
        self.assertTrue(math.isfinite(fc_boundary.predicted_kw))

        # Exceeds max_staleness_seconds -> abstains (None); also abstains on empty, all-missing, or too-short history.
        self.assertIsNone(model.predict(ctx_gappy, ForecastRequest(origin_utc=as_of + 300, horizon_seconds=3600)))
        self.assertIsNone(model.predict(ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, as_of + 300, as_of, ())), ForecastRequest(origin_utc=as_of)))
        self.assertIsNone(model.predict(ForecastContext(REF, as_of, "UTC", SeriesHistory(REF, as_of, as_of, (HistoryPoint(as_of, None, 0),))), ForecastRequest(origin_utc=as_of)))
        short_ctx = _make_context(T0, 288, lambda _ts, _dt: 100.0)
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(origin_utc=short_ctx.as_of_utc, horizon_seconds=3600)))
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(origin_utc=short_ctx.as_of_utc, horizon_seconds=2 * DAY_SEC)))

        # Persistent outage at 03:00 UTC across all days exercises global-median fallback without NaN.
        ctx_hole = _make_context(
            T0, 7 * 288,
            lambda _ts, dt: None if (dt.hour == 3 and dt.minute == 0) else 100.0 + 5.0 * dt.hour,
        )
        fc_hole = model.predict(ctx_hole, ForecastRequest(origin_utc=ctx_hole.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc_hole is not None and math.isfinite(fc_hole.predicted_kw)

        # Ultra-sparse 2-day history with 1 valid tick every 30m exercises sparse sigma_tod fallback.
        sparse_model = DiurnalRatioForecaster(
            lookback_seconds=3 * DAY_SEC, calibration_window_seconds=2 * DAY_SEC,
            calibration_stride_seconds=1800, min_calibration_samples=4,
        )
        ctx_sparse = _make_context(
            T0, 2 * 288 + 1,
            lambda ts, _dt: 80.0 + ((ts - T0) // 1800) % 5 if (ts - T0) % 1800 == 0 else None,
        )
        fc_sparse = sparse_model.predict(ctx_sparse, ForecastRequest(origin_utc=ctx_sparse.as_of_utc, horizon_seconds=1800, target_quantile=0.9))
        assert fc_sparse is not None and math.isfinite(fc_sparse.predicted_kw)

    def test_codec_roundtrip_config_validation_and_cpu_latency(self) -> None:
        cfg = DiurnalRatioConfig(
            lookback_seconds=21 * DAY_SEC,
            max_staleness_seconds=1800,
            normalize_by_active_entities=False,
            ratio_window_seconds=1800,
            damping_half_life_seconds=7200,
            min_ratio=0.5,
            max_ratio=2.5,
            calibration_window_seconds=14 * DAY_SEC,
            calibration_stride_seconds=3600,
            weight_half_life_seconds=7 * DAY_SEC,
            min_calibration_samples=12,
        )
        model = DiurnalRatioForecaster(config=cfg)
        self.assertIsInstance(model, Forecaster)
        codec = DiurnalRatioCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        store = InMemoryForecasterStore(default_registry())
        store.save(model, ArtifactProvenance("dr-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("dr-1").forecaster
        assert isinstance(loaded, DiurnalRatioForecaster)
        self.assertEqual(loaded.config, cfg)

        # Codec rejects wrong forecaster type and malformed/missing/extra JSON payloads.
        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        dummy_manifest = store.get_manifest("dr-1")
        for bad_payload in (b"[]", b"{}", json.dumps({**cfg.to_dict(), "extra": 1}).encode("utf-8")):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, dummy_manifest)

        # Config validation rejects bad types, unaligned spans, invalid ratio bounds, and unknown kwargs.
        bad_kwargs: tuple[dict[str, object], ...] = (
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": True},
            {"normalize_by_active_entities": 1},
            {"lookback_seconds": 3600, "max_staleness_seconds": 7200},
            {"min_ratio": 0.0},
            {"min_ratio": 1.2},
            {"max_ratio": 0.8},
            {"min_ratio": float("nan")},
            {"calibration_stride_seconds": 100},
            {"min_calibration_samples": 0},
            {"unknown_key": 42},
        )
        for kwargs in bad_kwargs:
            with self.assertRaises(ValueError):
                DiurnalRatioForecaster(None, **kwargs)
        with self.assertRaises(TypeError):
            DiurnalRatioForecaster(config="bad")  # type: ignore[arg-type]

        # Bit-for-bit identical prediction after reload and reasonable CPU latency on 35d history.
        n_full = 35 * 288
        ctx_full = _make_context(T0, n_full, lambda _ts, dt: 100.0 + 25.0 * math.sin(2.0 * math.pi * (dt.hour * 60 + dt.minute) / 1440.0))
        req = ForecastRequest(origin_utc=ctx_full.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(loaded.predict(ctx_full, req), model.predict(ctx_full, req))
        default_model = DiurnalRatioForecaster()
        # Take the best of 5 calls so a transient CI/hypervisor scheduling pause does not flake the budget check.
        timings_ms: list[float] = []
        fc_full = None
        for _ in range(5):
            t_start = time.perf_counter()
            fc_full = default_model.predict(ctx_full, req)
            timings_ms.append((time.perf_counter() - t_start) * 1000.0)
        assert fc_full is not None
        self.assertLess(min(timings_ms), 100.0)

        reg_dr = default_registry().create("diurnal_ratio", {"ratio_window_seconds": 1200})
        assert isinstance(reg_dr, DiurnalRatioForecaster)
        self.assertEqual(reg_dr.config.ratio_window_seconds, 1200)


if __name__ == "__main__":
    unittest.main()
