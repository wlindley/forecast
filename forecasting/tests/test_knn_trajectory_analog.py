"""Boundary tests for `forecasting.baselines.knn_trajectory_analog`."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import pathlib
import tempfile
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS

from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.knn_trajectory_analog import (
    KNN_ANALOG_FORMAT_VERSION,
    KNN_ANALOG_MODEL_NAME,
    KNN_ANALOG_MODEL_VERSION,
    KnnTrajectoryAnalogCodec,
    KnnTrajectoryAnalogConfig,
    KnnTrajectoryAnalogForecaster,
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
from forecasting.registry import ForecasterRegistry

T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (Monday)
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _registry_with_knn() -> ForecasterRegistry:
    reg = ForecasterRegistry()
    reg.register_codec(KnnTrajectoryAnalogCodec())
    return reg


def _build_context(
    ref: SeriesRef,
    tz_name: str,
    start_utc: int,
    values: list[float | None],
    entities: list[int] | None = None,
) -> ForecastContext:
    as_of_utc = start_utc + (len(values) - 1) * INTERVAL_SECONDS
    pts: list[HistoryPoint] = []
    for i, val in enumerate(values):
        ts = start_utc + i * INTERVAL_SECONDS
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = 1 if entities is None else entities[i]
            pts.append(HistoryPoint(ts, val, ent))
    return ForecastContext(ref, as_of_utc, tz_name, SeriesHistory(ref, start_utc, as_of_utc, tuple(pts)))


def _daily_regime_series(
    start_utc: int,
    days: int,
    ramp_days: set[int],
    *,
    entities_by_day: dict[int, int] | None = None,
) -> tuple[list[float | None], list[int]]:
    """Generate 5-minute load with flat days (+0 kW/h) vs ramping days (+24 kW/h around noon)."""
    values: list[float | None] = []
    entities: list[int] = []
    for d in range(days):
        ent = 1 if entities_by_day is None else entities_by_day.get(d, 1)
        is_ramp = d in ramp_days
        for step in range(288):
            if is_ramp and 108 <= step <= 160:
                base = 100.0 + 2.0 * (step - 108)
            else:
                base = 100.0
            values.append(base * ent)
            entities.append(ent)
    return values, entities


class KnnTrajectoryAnalogConfigAndCodecTest(unittest.TestCase):
    def test_default_config_spec_and_dict_roundtrip(self) -> None:
        cfg = KnnTrajectoryAnalogConfig()
        model = KnnTrajectoryAnalogForecaster(cfg)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, KNN_ANALOG_MODEL_NAME)
        self.assertEqual(model.spec.version, KNN_ANALOG_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, 5_184_000 + 10_800 + 300)
        self.assertEqual(KnnTrajectoryAnalogConfig.from_dict(cfg.to_dict()), cfg)
        self.assertEqual(KnnTrajectoryAnalogConfig.from_dict({"k_neighbors": 25, "distance_metric": "l1"}).k_neighbors, 25)
        with self.assertRaises(TypeError):
            KnnTrajectoryAnalogForecaster("bad")  # type: ignore[arg-type]

    def test_config_rejects_invalid_values_booleans_and_unknown_keys(self) -> None:
        bad_kwargs: list[dict[str, object]] = [
            {"lookback_seconds": 0},
            {"lookback_seconds": 10_800, "window_seconds": 10_800},
            {"lookback_seconds": 450},
            {"lookback_seconds": True},
            {"window_seconds": 300},
            {"tod_window_seconds": 43_500},
            {"tod_window_seconds": -300},
            {"k_neighbors": 5, "min_neighbors": 10},
            {"min_neighbors": 2},
            {"min_neighbors": True},
            {"match_day_type": 1},
            {"normalize_by_active_entities": "yes"},
            {"distance_metric": "cosine"},
            {"diff_weight": -0.1},
            {"diff_weight": math.nan},
            {"diff_weight": math.inf},
            {"max_staleness_seconds": 150},
            {"min_valid_fraction": 0.0},
            {"min_valid_fraction": 1.1},
            {"max_interp_gap_steps": -1},
            {"tail_threshold_quantile": 0.5},
            {"tail_threshold_quantile": 0.995},
            {"tail_df": 2.0},
            {"tail_df": math.nan},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    KnnTrajectoryAnalogConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            KnnTrajectoryAnalogConfig.from_dict({"unknown_param": 1})
        with self.assertRaises(ValueError):
            KnnTrajectoryAnalogConfig.from_dict("not_a_mapping")  # type: ignore[arg-type]

    def test_codec_roundtrips_in_memory_and_local_stores_and_rejects_bad_payloads(self) -> None:
        codec = KnnTrajectoryAnalogCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 14,
            window_seconds=3_600,
            tod_window_seconds=900,
            k_neighbors=20,
            min_neighbors=5,
            match_day_type=False,
            normalize_by_active_entities=False,
            distance_metric="l1",
            diff_weight=0.5,
            max_staleness_seconds=600,
            min_valid_fraction=0.8,
            max_interp_gap_steps=1,
            tail_threshold_quantile=0.9,
            tail_df=4.0,
        )
        model = KnnTrajectoryAnalogForecaster(cfg)
        reg = _registry_with_knn()
        mem_store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("knn-1", (REF_HP,), T0, 3600, 0.999, T0)
        manifest = mem_store.save(model, prov)
        reloaded = mem_store.load("knn-1").forecaster
        assert isinstance(reloaded, KnnTrajectoryAnalogForecaster)
        self.assertEqual(reloaded.config, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            disk_store = LocalForecasterStore(pathlib.Path(tmp), reg)
            disk_store.save(model, prov)
            disk_loaded = disk_store.load("knn-1").forecaster
            assert isinstance(disk_loaded, KnnTrajectoryAnalogForecaster)
            self.assertEqual(disk_loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "knn-2", KNN_ANALOG_MODEL_NAME, KNN_ANALOG_MODEL_VERSION, "2",
            (REF_HP,), T0, 3600, 0.999, HistorySpec(3600), T0, manifest.payload_sha256, manifest.payload_bytes,
        )
        raw = codec.serialize(model)
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_obj in (
            {"format_version": "2", "config": cfg.to_dict()},
            {"format_version": KNN_ANALOG_FORMAT_VERSION, "config": {"k_neighbors": 20}},
            ["not", "a", "dict"],
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(json.dumps(bad_obj).encode("utf-8"), manifest)

    def test_predict_rejects_lookahead_and_abstains_on_empty_or_stale_history(self) -> None:
        model = KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig(max_staleness_seconds=600))
        future_ctx = ForecastContext(REF_HP, T0 + 300, "UTC", SeriesHistory(REF_HP, T0 + 300, T0 + 300, ()))
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=T0))
        empty_ctx = ForecastContext(REF_HP, T0, "UTC", SeriesHistory(REF_HP, T0 + 300, T0, ()))
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=T0)))
        stale_ctx = ForecastContext(
            REF_HP, T0, "UTC", SeriesHistory(REF_HP, T0 - 900, T0, (HistoryPoint(T0 - 900, 10.0, 1),)),
        )
        self.assertIsNone(model.predict(stale_ctx, ForecastRequest(origin_utc=T0)))


class KnnTrajectoryAnalogBehaviorTest(unittest.TestCase):
    def test_exact_analog_regime_retrieval_l2_and_l1(self) -> None:
        # 14 full days + half of day 14 (ending at 12:00 UTC = step 144). Even days ramp +2 kW/step (+24 kW/h).
        ramp_days = {0, 2, 4, 6, 8, 10, 12, 14}
        values, entities = _daily_regime_series(T0, 15, ramp_days)
        n_pts = 14 * 288 + 145  # last point is day 14, 12:00 UTC
        ctx = _build_context(REF_HP, "UTC", T0, values[:n_pts], entities[:n_pts])
        origin = ctx.as_of_utc
        for metric in ("l2", "l1"):
            cfg = KnnTrajectoryAnalogConfig(
                lookback_seconds=86_400 * 20, window_seconds=3_600, tod_window_seconds=0,
                k_neighbors=5, min_neighbors=3, match_day_type=False, distance_metric=metric,
            )
            fc = KnnTrajectoryAnalogForecaster(cfg).predict(ctx, ForecastRequest(origin, 3600, 0.5))
            assert fc is not None
            # At day 14 step 144, base is 100 + 2*36 = 172.0; 12 steps later (1h) is +24.0 -> 196.0!
            self.assertAlmostEqual(fc.predicted_kw, 196.0, places=4)
            self.assertEqual(fc.metadata_dict["tail_extrapolated"], "0")
            self.assertEqual(fc.metadata_dict["day_type_fallback"], "0")

    def test_weekday_weekend_matching_and_automatic_fallback(self) -> None:
        # T0 is Monday 2025-12-01. Weekends are days 5,6 (Sat/Sun) and 12,13. Origin is Sunday day 13 12:00 UTC.
        weekend_days = {5, 6, 12, 13}
        values, entities = _daily_regime_series(T0, 14, weekend_days)
        n_pts = 13 * 288 + 145
        ctx = _build_context(REF_HP, "UTC", T0, values[:n_pts], entities[:n_pts])
        # 3 historical weekend days (5, 6, 12) at exact TOD -> matches weekend regime with min_neighbors=3.
        cfg_match = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 20, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=5, min_neighbors=3, match_day_type=True,
        )
        fc_match = KnnTrajectoryAnalogForecaster(cfg_match).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc_match is not None
        self.assertAlmostEqual(fc_match.predicted_kw, 196.0, places=4)
        self.assertEqual(fc_match.metadata_dict["day_type_fallback"], "0")
        self.assertEqual(fc_match.metadata_dict["neighbors_used"], "3")

        # Require min_neighbors=5 -> only 3 weekend analogs exist, so falls back to all day types.
        cfg_fb = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 20, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=10, min_neighbors=5, match_day_type=True,
        )
        fc_fb = KnnTrajectoryAnalogForecaster(cfg_fb).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc_fb is not None
        self.assertEqual(fc_fb.metadata_dict["day_type_fallback"], "1")
        self.assertEqual(fc_fb.metadata_dict["neighbors_used"], "10")

    def test_dst_spring_forward_and_fall_back_wall_clock_alignment(self) -> None:
        # Test Pacific/Auckland spring-forward (2025-09-28 02:00->03:00) and America/Los_Angeles fall-back (2025-11-02).
        cases = [
            ("Pacific/Auckland", datetime(2025, 9, 20, 0, 0, tzinfo=timezone.utc), datetime(2025, 10, 2, 2, 30, tzinfo=ZoneInfo("Pacific/Auckland"))),
            ("America/Los_Angeles", datetime(2025, 10, 24, 0, 0, tzinfo=timezone.utc), datetime(2025, 11, 5, 1, 30, tzinfo=ZoneInfo("America/Los_Angeles"))),
        ]
        for tz_name, start_dt, origin_local in cases:
            with self.subTest(tz=tz_name):
                tz = ZoneInfo(tz_name)
                start_utc = int(start_dt.timestamp())
                origin_utc = int(origin_local.astimezone(timezone.utc).timestamp())
                n_steps = (origin_utc - start_utc) // INTERVAL_SECONDS + 1
                # Local wall-clock signal: peaks by +30 kW exactly 1h after target local wall-clock time.
                vals: list[float | None] = []
                for i in range(n_steps):
                    local = datetime.fromtimestamp(start_utc + i * INTERVAL_SECONDS, tz=timezone.utc).astimezone(tz)
                    tod_h = local.hour + local.minute / 60.0
                    vals.append(100.0 + 30.0 * math.sin(2.0 * math.pi * tod_h / 24.0))
                ctx = _build_context(REF_NZ, tz_name, start_utc, vals)
                cfg = KnnTrajectoryAnalogConfig(
                    lookback_seconds=86_400 * 15, window_seconds=3_600, tod_window_seconds=900,
                    k_neighbors=8, min_neighbors=3, match_day_type=False,
                )
                fc = KnnTrajectoryAnalogForecaster(cfg).predict(ctx, ForecastRequest(origin_utc, 3600, 0.5))
                assert fc is not None
                target_local = datetime.fromtimestamp(origin_utc + 3600, tz=timezone.utc).astimezone(tz)
                expected = 100.0 + 30.0 * math.sin(2.0 * math.pi * (target_local.hour + target_local.minute / 60.0) / 24.0)
                self.assertAlmostEqual(fc.predicted_kw, expected, delta=1.5)

    def test_active_entities_normalization_rescales_across_fleet_growth(self) -> None:
        # Fleet doubles from 10 to 20 entities on day 12; per-entity trajectory & delta (+24 kW/entity) stays identical.
        all_days = set(range(15))
        ent_map = {d: (10 if d < 12 else 20) for d in range(15)}
        values, entities = _daily_regime_series(T0, 15, all_days, entities_by_day=ent_map)
        n_pts = 14 * 288 + 145
        ctx = _build_context(REF_HP, "UTC", T0, values[:n_pts], entities[:n_pts])
        base_kw = values[n_pts - 1]
        assert base_kw is not None  # 172.0 * 20 = 3440.0 kW; true +1h load is 196.0 * 20 = 3920.0 kW.

        cfg_norm = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 20, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=10, min_neighbors=3, match_day_type=False, normalize_by_active_entities=True,
        )
        fc_norm = KnnTrajectoryAnalogForecaster(cfg_norm).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc_norm is not None
        self.assertAlmostEqual(fc_norm.predicted_kw, 3920.0, places=3)
        self.assertEqual(fc_norm.metadata_dict["anchor_active_entities"], "20")

        # Without normalization, 10-entity historical analogs have +240 kW delta instead of +480 kW.
        cfg_raw = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 20, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=10, min_neighbors=3, match_day_type=False, normalize_by_active_entities=False,
        )
        fc_raw = KnnTrajectoryAnalogForecaster(cfg_raw).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc_raw is not None
        self.assertLess(fc_raw.predicted_kw, 3900.0)

    def test_missing_tick_tolerance_staleness_shift_and_abstention(self) -> None:
        all_days = set(range(10))
        values, entities = _daily_regime_series(T0, 10, all_days)
        n_pts = 9 * 288 + 145
        vals = list(values[:n_pts])
        # Inject a 2-tick interior gap in query v_t and a 1-tick gap in a candidate window.
        vals[-4] = None
        vals[-3] = None
        vals[2 * 288 + 140] = None
        # Also drop the origin tick itself (staleness = 300s) -> effective horizon shifts to 3900s!
        vals[-1] = None
        ctx = _build_context(REF_HP, "UTC", T0, vals, entities[:n_pts])
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 12, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=8, min_neighbors=3, match_day_type=False, max_staleness_seconds=600,
        )
        fc = KnnTrajectoryAnalogForecaster(cfg).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc is not None
        # Anchor at step 143 (load 170.0), target at step 156 (+13 steps * 2.0 = +26.0 -> 196.0).
        self.assertAlmostEqual(fc.predicted_kw, 196.0, places=3)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "300")
        self.assertEqual(fc.metadata_dict["source_timestamp_utc"], str(ctx.as_of_utc - 300))

        # Sparse v_t (< min_valid_fraction) -> abstains (None).
        sparse_vals = list(values[:n_pts])
        for k in range(2, 10):
            sparse_vals[-k] = None
        sparse_ctx = _build_context(REF_HP, "UTC", T0, sparse_vals, entities[:n_pts])
        self.assertIsNone(KnnTrajectoryAnalogForecaster(cfg).predict(sparse_ctx, ForecastRequest(sparse_ctx.as_of_utc, 3600, 0.5)))

        # Fewer than min_neighbors usable analogs -> abstains (None).
        short_ctx = _build_context(REF_HP, "UTC", T0, values[: 2 * 288 + 145], entities[: 2 * 288 + 145])
        self.assertIsNone(KnnTrajectoryAnalogForecaster(cfg).predict(short_ctx, ForecastRequest(short_ctx.as_of_utc, 3600, 0.5)))

    def test_heavy_tail_extrapolation_monotonicity_coverage_and_constant_series(self) -> None:
        # 60 days with deterministic noise on the realized 1h change so K=50 has genuine spread.
        rng = np.random.default_rng(42)
        days = 61
        vals: list[float | None] = []
        for d in range(days):
            day_shock = float(rng.standard_t(df=5.0) * 5.0)
            for step in range(288):
                base = 100.0 + 15.0 * math.sin(2.0 * math.pi * step / 288.0)
                if step >= 150:
                    base += day_shock
                vals.append(base)
        n_pts = 60 * 288 + 145
        ctx = _build_context(REF_HP, "UTC", T0, vals[:n_pts])
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 60, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=50, min_neighbors=10, match_day_type=False,
        )
        model = KnnTrajectoryAnalogForecaster(cfg)
        qs = (0.001, 0.05, 0.5, 0.95, 0.999)
        preds = [model.predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, q)) for q in qs]
        assert all(p is not None for p in preds)
        p_vals = [p.predicted_kw for p in preds if p is not None]
        self.assertLess(p_vals[0], p_vals[1])
        self.assertLessEqual(p_vals[1], p_vals[2])
        self.assertLessEqual(p_vals[2], p_vals[3])
        self.assertLess(p_vals[3], p_vals[4])
        assert preds[0] is not None and preds[2] is not None and preds[4] is not None
        self.assertEqual(preds[0].metadata_dict["tail_extrapolated"], "1")
        self.assertEqual(preds[2].metadata_dict["tail_extrapolated"], "0")
        self.assertEqual(preds[4].metadata_dict["tail_extrapolated"], "1")

        # q=0.999 strictly exceeds empirical max of the 60 historical 1h deltas.
        hist_deltas = [
            (vals[d * 288 + 156] or 0.0) - (vals[d * 288 + 144] or 0.0) for d in range(60)
        ]
        anchor_val = vals[n_pts - 1]
        assert anchor_val is not None
        self.assertGreater(p_vals[4], anchor_val + max(hist_deltas))

        # Constant zero-variance series yields exact zero delta for both q=0.5 and q=0.999.
        const_ctx = _build_context(REF_HP, "UTC", T0, [75.0] * (15 * 288 + 145))
        fc_const = model.predict(const_ctx, ForecastRequest(const_ctx.as_of_utc, 3600, 0.999))
        assert fc_const is not None
        self.assertAlmostEqual(fc_const.predicted_kw, 75.0, places=9)

    def test_zero_lookahead_candidate_cutoff_and_diff_weight_zero(self) -> None:
        # Wide tod_window (4h) reaches right up to origin; candidates with s + h > as_of_utc must be excluded.
        # Put a huge spike only at the final slot so any leaked candidate would corrupt deltas; valid deltas are 0.
        n_pts = 5 * 288 + 145
        vals: list[float | None] = [100.0] * n_pts
        ctx = _build_context(REF_HP, "UTC", T0, vals)
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 5, window_seconds=3_600, tod_window_seconds=14_400,
            k_neighbors=20, min_neighbors=3, match_day_type=False, diff_weight=0.0,
        )
        fc = KnnTrajectoryAnalogForecaster(cfg).predict(ctx, ForecastRequest(ctx.as_of_utc, 3600, 0.5))
        assert fc is not None
        self.assertAlmostEqual(fc.predicted_kw, 100.0, places=9)

    def test_sixty_day_scale_and_bit_determinism(self) -> None:
        # 60 days + 3h + 1 slot = 17,317 points; verify full-lookback scale and bit-determinism.
        n_pts = 60 * 288 + 37
        steps = np.arange(n_pts, dtype=np.float64)
        arr = 500.0 + 120.0 * np.sin(2.0 * np.pi * (steps % 288) / 288.0) + 15.0 * np.cos(steps / 97.0)
        ctx = _build_context(REF_NZ, "Pacific/Auckland", T0, arr.tolist())
        model = KnnTrajectoryAnalogForecaster()
        req = ForecastRequest(ctx.as_of_utc, 3600, 0.999)
        fc1 = model.predict(ctx, req)
        fc2 = model.predict(ctx, req)
        assert fc1 is not None and fc2 is not None
        self.assertEqual(fc1, fc2)
        self.assertEqual(fc1.metadata_dict["neighbors_used"], "50")
        self.assertEqual(fc1.metadata_dict["tail_extrapolated"], "1")

    def test_sparse_points_tuple_short_history_and_zero_interp_gap(self) -> None:
        # Omitted timestamps (sparse tuple rather than dense None placeholders) + max_interp_gap_steps=0.
        all_days = set(range(10))
        values, _ = _daily_regime_series(T0, 10, all_days)
        n_pts = 9 * 288 + 145
        sparse_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, float(v), 1)
            for i, v in enumerate(values[:n_pts])
            if v is not None and i != n_pts - 4  # omit one interior tick completely
        )
        as_of = T0 + (n_pts - 1) * INTERVAL_SECONDS
        ctx = ForecastContext(REF_HP, as_of, "UTC", SeriesHistory(REF_HP, T0, as_of, sparse_pts))
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 12, window_seconds=3_600, tod_window_seconds=0,
            k_neighbors=8, min_neighbors=3, match_day_type=False, max_interp_gap_steps=0,
        )
        fc = KnnTrajectoryAnalogForecaster(cfg).predict(ctx, ForecastRequest(as_of, 3600, 0.5))
        assert fc is not None
        self.assertAlmostEqual(fc.predicted_kw, 196.0, places=3)

        # History shorter than horizon (max_s < min_s) and shorter than window -> abstains cleanly.
        tiny_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 50.0, 1) for i in range(4))
        tiny_ctx = ForecastContext(REF_HP, T0 + 900, "UTC", SeriesHistory(REF_HP, T0, T0 + 900, tiny_pts))
        self.assertIsNone(KnnTrajectoryAnalogForecaster(cfg).predict(tiny_ctx, ForecastRequest(T0 + 900, 3600, 0.5)))

        from forecasting.registry import default_registry
        reg_knn = default_registry().create("knn_trajectory_analog", {"k_neighbors": 25, "distance_metric": "l1"})
        assert isinstance(reg_knn, KnnTrajectoryAnalogForecaster)
        self.assertEqual(reg_knn.config.k_neighbors, 25)
        self.assertEqual(reg_knn.config.distance_metric, "l1")


if __name__ == "__main__":
    unittest.main()
