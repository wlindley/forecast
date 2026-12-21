from __future__ import annotations

from datetime import datetime, timezone
import time
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.seasonal_quantile import (
    DEFAULT_LOOKBACK_SECONDS,
    SEASONAL_QUANTILE_FORMAT_VERSION,
    SEASONAL_QUANTILE_MODEL_NAME,
    SEASONAL_QUANTILE_MODEL_VERSION,
    SeasonalQuantileCodec,
    SeasonalQuantileForecaster,
)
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
from forecasting.registry import ForecasterRegistry

DAY_SECONDS = 86_400
MON_UTC = int(datetime(2025, 12, 8, 12, 0, tzinfo=timezone.utc).timestamp())
SAT_UTC = int(datetime(2025, 12, 6, 12, 0, tzinfo=timezone.utc).timestamp())
HP_REF = SeriesRef("heatpump", "fleet_total")
NZ_REF = SeriesRef("nz_emi", "total", "NZ")


def _make_context(
    ref: SeriesRef,
    as_of_utc: int,
    tz_name: str,
    points: tuple[HistoryPoint, ...],
) -> ForecastContext:
    start_utc = points[0].timestamp_utc if points else as_of_utc + INTERVAL_SECONDS
    return ForecastContext(ref, as_of_utc, tz_name, SeriesHistory(ref, start_utc, as_of_utc, points))


def _dense_points(
    start_utc: int,
    end_utc: int,
    *,
    tz_name: str = "UTC",
    weekday_load: float = 100.0,
    weekend_load: float = 200.0,
    active_entities: int = 10,
) -> tuple[HistoryPoint, ...]:
    tz = ZoneInfo(tz_name)
    pts: list[HistoryPoint] = []
    for ts in range(start_utc, end_utc + INTERVAL_SECONDS, INTERVAL_SECONDS):
        local = datetime.fromtimestamp(ts, tz=tz)
        load = weekend_load if local.weekday() >= 5 else weekday_load
        pts.append(HistoryPoint(ts, load, active_entities))
    return tuple(pts)


class SeasonalQuantileForecasterTest(unittest.TestCase):
    def test_weekday_weekend_stratification_and_metadata(self) -> None:
        model = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=4,
            normalize_by_active_entities=False,
        )
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, SEASONAL_QUANTILE_MODEL_NAME)
        self.assertEqual(model.spec.version, SEASONAL_QUANTILE_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, 14 * DAY_SECONDS + INTERVAL_SECONDS)

        origin = MON_UTC
        target_ts = origin + 3600
        pts = tuple(
            HistoryPoint(target_ts - d * DAY_SECONDS, 250.0 if datetime.fromtimestamp(target_ts - d * DAY_SECONDS, tz=timezone.utc).weekday() >= 5 else 100.0 + d, 10)
            for d in range(14, 0, -1)
        )
        ctx = _make_context(HP_REF, origin, "UTC", pts)
        fc_wd = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_wd is not None
        self.assertEqual(fc_wd.predicted_kw, 114.0)
        self.assertEqual(fc_wd.metadata_dict["day_type"], "weekday")
        self.assertEqual(fc_wd.metadata_dict["used_fallback"], "false")
        self.assertEqual(fc_wd.metadata_dict["pool_size"], "10")
        self.assertEqual(fc_wd.metadata_dict["scale_active_entities"], "none")

        sat_origin = SAT_UTC
        sat_pts = tuple(p for p in pts if p.timestamp_utc <= sat_origin)
        sat_ctx = _make_context(HP_REF, sat_origin, "UTC", sat_pts)
        model_wknd = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=2,
            normalize_by_active_entities=False,
        )
        fc_we = model_wknd.predict(sat_ctx, ForecastRequest(origin_utc=sat_origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_we is not None
        self.assertEqual(fc_we.predicted_kw, 250.0)
        self.assertEqual(fc_we.metadata_dict["day_type"], "weekend")
        self.assertEqual(fc_we.metadata_dict["used_fallback"], "false")
        self.assertEqual(fc_we.metadata_dict["pool_size"], "2")

    def test_fallback_to_all_day_types_missingness_and_abstention(self) -> None:
        origin = SAT_UTC
        target_ts = origin + 3600
        pts_list: list[HistoryPoint] = []
        for d in range(8, 0, -1):
            ts = target_ts - d * DAY_SECONDS
            is_we = datetime.fromtimestamp(ts, tz=timezone.utc).weekday() >= 5
            if d == 7:
                pts_list.append(HistoryPoint(ts, None, 0))
            else:
                pts_list.append(HistoryPoint(ts, 300.0 if is_we else 100.0, 5))
        ctx = _make_context(HP_REF, origin, "UTC", tuple(pts_list))

        model = SeasonalQuantileForecaster(
            lookback_seconds=10 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=4,
            normalize_by_active_entities=False,
        )
        fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, 300.0)
        self.assertEqual(fc.metadata_dict["used_fallback"], "true")
        self.assertEqual(fc.metadata_dict["pool_size"], "7")

        strict = SeasonalQuantileForecaster(
            lookback_seconds=10 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=8,
        )
        self.assertIsNone(strict.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600)))

        empty_ctx = _make_context(HP_REF, origin, "UTC", ())
        all_missing_ctx = _make_context(HP_REF, origin, "UTC", (HistoryPoint(origin, None, 0),))
        too_old_ctx = _make_context(HP_REF, origin, "UTC", (HistoryPoint(origin - 10 * DAY_SECONDS - 300, 50.0, 1),))
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=origin)))
        self.assertIsNone(model.predict(all_missing_ctx, ForecastRequest(origin_utc=origin)))
        self.assertIsNone(model.predict(too_old_ctx, ForecastRequest(origin_utc=origin)))

    def test_midnight_wraparound_slot_window(self) -> None:
        origin = int(datetime(2025, 12, 8, 23, 0, tzinfo=timezone.utc).timestamp())
        pts: list[HistoryPoint] = []
        for d in range(4, 0, -1):
            base = int(datetime(2025, 12, 9 - d, 0, 0, tzinfo=timezone.utc).timestamp())
            pts.append(HistoryPoint(base - INTERVAL_SECONDS, 80.0, 2))
            pts.append(HistoryPoint(base, 90.0, 2))
            pts.append(HistoryPoint(base + INTERVAL_SECONDS, 100.0, 2))
            pts.append(HistoryPoint(base + 2 * INTERVAL_SECONDS, 999.0, 2))
        pts.sort(key=lambda p: p.timestamp_utc)
        ctx = _make_context(HP_REF, origin, "UTC", tuple(pts))
        model = SeasonalQuantileForecaster(
            lookback_seconds=7 * DAY_SECONDS, slot_window=1, half_life_days=None, min_samples=6,
            normalize_by_active_entities=False,
        )
        fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, 100.0)
        self.assertEqual(fc.metadata_dict["target_slot"], "0")

    def test_auckland_dst_spring_forward_and_fall_back(self) -> None:
        nz = ZoneInfo("Pacific/Auckland")
        spring_origin = int(datetime(2025, 9, 29, 2, 0, tzinfo=nz).timestamp())
        spring_start = int(datetime(2025, 9, 24, 0, 0, tzinfo=nz).timestamp())
        pts_spring: list[HistoryPoint] = []
        for ts in range(spring_start, spring_origin + INTERVAL_SECONDS, INTERVAL_SECONDS):
            loc = datetime.fromtimestamp(ts, tz=nz)
            val = 420.0 if (loc.hour == 3 and loc.minute == 0) else 10.0
            pts_spring.append(HistoryPoint(ts, val, 1))
        ctx_spring = _make_context(NZ_REF, spring_origin, "Pacific/Auckland", tuple(pts_spring))
        model = SeasonalQuantileForecaster(
            lookback_seconds=7 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=3,
            normalize_by_active_entities=False,
        )
        fc_spring = model.predict(ctx_spring, ForecastRequest(origin_utc=spring_origin, horizon_seconds=3600))
        assert fc_spring is not None
        self.assertEqual(fc_spring.predicted_kw, 420.0)
        self.assertEqual(fc_spring.metadata_dict["pool_size"], "3")

        fc_gap = model.predict(ctx_spring, ForecastRequest(origin_utc=spring_origin, horizon_seconds=1800))
        assert fc_gap is not None
        self.assertEqual(fc_gap.predicted_kw, 10.0)
        self.assertEqual(fc_gap.metadata_dict["pool_size"], "3")

        fb_origin = int(datetime(2026, 4, 5, 4, 0, tzinfo=nz).timestamp())
        fb_start = int(datetime(2026, 4, 4, 0, 0, tzinfo=nz).timestamp())
        fold0_ts = int(datetime(2026, 4, 5, 2, 30, tzinfo=nz, fold=0).timestamp())
        fold1_ts = int(datetime(2026, 4, 5, 2, 30, tzinfo=nz, fold=1).timestamp())
        self.assertEqual(fold1_ts - fold0_ts, 3600)
        pts_fb = (
            HistoryPoint(fb_start, 50.0, 1),
            HistoryPoint(fold0_ts, 111.0, 1),
            HistoryPoint(fold1_ts, 222.0, 1),
        )
        ctx_fb = _make_context(NZ_REF, fb_origin, "Pacific/Auckland", pts_fb)
        model_fb = SeasonalQuantileForecaster(
            lookback_seconds=7 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=2,
            normalize_by_active_entities=False,
        )
        fc_fb = model_fb.predict(ctx_fb, ForecastRequest(origin_utc=fb_origin, horizon_seconds=22 * 3600 + 1800))
        assert fc_fb is not None
        self.assertEqual(fc_fb.predicted_kw, 222.0)
        self.assertEqual(fc_fb.metadata_dict["pool_size"], "2")

    def test_active_entities_scaling_and_negative_loads(self) -> None:
        origin = MON_UTC
        target_ts = origin + 3600
        pts = tuple(
            HistoryPoint(target_ts - d * DAY_SECONDS, 50.0, 10) for d in (11, 10, 7, 6, 5)
        ) + (HistoryPoint(origin, 120.0, 20),)
        ctx = _make_context(HP_REF, origin, "UTC", pts)

        scaled = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=5,
            normalize_by_active_entities=True,
        )
        raw = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=5,
            normalize_by_active_entities=False,
        )
        fc_scaled = scaled.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600))
        fc_raw = raw.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600))
        assert fc_scaled is not None and fc_raw is not None
        self.assertAlmostEqual(fc_scaled.predicted_kw, 100.0)
        self.assertEqual(fc_scaled.metadata_dict["scale_active_entities"], "20")
        self.assertAlmostEqual(fc_raw.predicted_kw, 50.0)

        neg_pts = tuple(
            HistoryPoint(target_ts - d * DAY_SECONDS, -20.0, 2) for d in (11, 10, 7, 6, 5)
        ) + (HistoryPoint(origin, -30.0, 4),)
        fc_neg = scaled.predict(_make_context(NZ_REF, origin, "UTC", neg_pts), ForecastRequest(origin_utc=origin))
        assert fc_neg is not None
        self.assertAlmostEqual(fc_neg.predicted_kw, -40.0)

        ctx_no_norm = ForecastContext(ctx.series, ctx.as_of_utc, ctx.timezone, ctx.target, normalize_by_active_entities=False)
        fc_ctx_disabled = scaled.predict(ctx_no_norm, ForecastRequest(origin_utc=origin, horizon_seconds=3600))
        assert fc_ctx_disabled is not None
        self.assertAlmostEqual(fc_ctx_disabled.predicted_kw, 50.0)

    def test_recency_weighting_and_finite_sample_adjustment(self) -> None:
        origin = MON_UTC
        target_ts = origin + 3600
        wd_days = [d for d in range(14, 0, -1) if datetime.fromtimestamp(target_ts - d * DAY_SECONDS, tz=timezone.utc).weekday() < 5]
        pts = tuple(
            HistoryPoint(target_ts - d * DAY_SECONDS, 100.0 if i < 6 else 200.0, 1)
            for i, d in enumerate(wd_days)
        )
        ctx = _make_context(HP_REF, origin, "UTC", pts)

        unif = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=None, min_samples=5,
            normalize_by_active_entities=False,
        )
        fc_u = unif.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_u is not None
        self.assertEqual(fc_u.predicted_kw, 100.0)
        self.assertAlmostEqual(float(fc_u.metadata_dict["n_eff"]), 10.0, places=5)
        self.assertAlmostEqual(float(fc_u.metadata_dict["q_adjusted"]), 0.5, places=5)

        decay = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=2.0, min_samples=5,
            normalize_by_active_entities=False,
        )
        fc_d = decay.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_d is not None
        self.assertEqual(fc_d.predicted_kw, 200.0)
        self.assertLess(float(fc_d.metadata_dict["n_eff"]), 10.0)

        tiny_hl = SeasonalQuantileForecaster(
            lookback_seconds=14 * DAY_SECONDS, slot_window=0, half_life_days=1e-4, min_samples=5,
            normalize_by_active_entities=False,
        )
        fc_tiny = tiny_hl.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_tiny is not None
        self.assertEqual(fc_tiny.predicted_kw, 200.0)

    def test_validation_lookahead_latency_and_codec_roundtrip(self) -> None:
        for bad_kwargs in (
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"lookback_seconds": True},
            {"slot_window": -1},
            {"slot_window": 145},
            {"slot_window": True},
            {"half_life_days": 0.0},
            {"half_life_days": -5.0},
            {"half_life_days": float("nan")},
            {"half_life_days": True},
            {"min_samples": 0},
            {"min_samples": False},
            {"normalize_by_active_entities": 1},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    SeasonalQuantileForecaster(**bad_kwargs)

        model = SeasonalQuantileForecaster(
            lookback_seconds=DEFAULT_LOOKBACK_SECONDS, slot_window=2, half_life_days=None,
            min_samples=12, normalize_by_active_entities=False,
        )
        future_ctx = _make_context(HP_REF, MON_UTC + 300, "UTC", ())
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=MON_UTC))

        codec = SeasonalQuantileCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        self.assertEqual(codec.format_version, SEASONAL_QUANTILE_FORMAT_VERSION)
        reg = ForecasterRegistry()
        reg.register_codec(codec)
        store = InMemoryForecasterStore(reg)
        store.save(model, ArtifactProvenance("sq-1", (HP_REF,), MON_UTC, 3600, 0.999, MON_UTC))
        loaded = store.load("sq-1").forecaster
        assert isinstance(loaded, SeasonalQuantileForecaster)
        self.assertEqual(loaded.lookback_seconds, DEFAULT_LOOKBACK_SECONDS)
        self.assertEqual(loaded.slot_window, 2)
        self.assertIsNone(loaded.half_life_days)
        self.assertEqual(loaded.min_samples, 12)
        self.assertFalse(loaded.normalize_by_active_entities)

        with self.assertRaises(TypeError):
            codec.serialize(object())  # type: ignore[arg-type]
        dummy_manifest = ArtifactManifest(
            "sq-1", SEASONAL_QUANTILE_MODEL_NAME, SEASONAL_QUANTILE_MODEL_VERSION,
            SEASONAL_QUANTILE_FORMAT_VERSION, (HP_REF,), MON_UTC, 3600, 0.999,
            HistorySpec(300), MON_UTC, "0" * 64, 2,
        )
        for bad_payload in (b"{}", b"[]", b"not-json", b'{"lookback_seconds": 3600}'):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, dummy_manifest)

        pts_42d = _dense_points(MON_UTC - DEFAULT_LOOKBACK_SECONDS, MON_UTC, tz_name="Pacific/Auckland")
        ctx_42d = _make_context(NZ_REF, MON_UTC, "Pacific/Auckland", pts_42d)
        fast_model = SeasonalQuantileForecaster()
        req = ForecastRequest(origin_utc=MON_UTC, horizon_seconds=3600, target_quantile=0.999)
        self.assertIsNotNone(fast_model.predict(ctx_42d, req))
        samples_ms: list[float] = []
        for _ in range(50):
            t0 = time.process_time()
            fc = fast_model.predict(ctx_42d, req)
            samples_ms.append((time.process_time() - t0) * 1000.0)
            assert fc is not None
        self.assertLess(sorted(samples_ms)[len(samples_ms) // 2], 25.0)

        from forecasting.registry import default_registry
        reg_sq = default_registry().create("seasonal_quantile", {"slot_window": 2, "half_life_days": None})
        assert isinstance(reg_sq, SeasonalQuantileForecaster)
        self.assertEqual(reg_sq.slot_window, 2)
        self.assertIsNone(reg_sq.half_life_days)


if __name__ == "__main__":
    unittest.main()
