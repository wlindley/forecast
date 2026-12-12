"""Boundary and property tests for `forecasting.baselines.diurnal_ratio`."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import math
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.baselines.diurnal_ratio import (
    DiurnalRatioConfig,
    DiurnalRatioForecaster,
)
from forecasting.models import (
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)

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


if __name__ == "__main__":
    unittest.main()
