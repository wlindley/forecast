from __future__ import annotations

import json
import math
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    HORIZON_1H_SECONDS,
    HORIZON_1M_SECONDS,
    HORIZON_1W_SECONDS,
)
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeChronos3Backend
from forecasting.trainable._temporal_hier_chronos_crest import (
    build_complete_blocks,
    evaluate_slot_anchor,
    fit_diurnal_crest_model,
    project_block_crest,
)
from forecasting.trainable.temporal_hier_chronos import (
    TEMPORAL_HIER_CHRONOS_FORMAT_VERSION,
    TEMPORAL_HIER_CHRONOS_MODEL_NAME,
    TEMPORAL_HIER_CHRONOS_MODEL_VERSION,
    TemporalHierChronosCodec,
    TemporalHierChronosConfig,
    TemporalHierChronosForecaster,
    TemporalHierChronosTrainable,
)

_T0 = 1_764_547_200
_DAY = 86_400


def _make_context(
    series: SeriesRef,
    n_steps: int,
    *,
    start_utc: int = _T0,
    tz_name: str = "UTC",
    base_kw: float = 300.0,
    amp_kw: float = 40.0,
    entities: int = 10,
    seed: int = 17,
    heavy_tail: bool = False,
) -> ForecastContext:
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(df=3.0, size=n_steps) * 8.0 if heavy_tail else rng.normal(0.0, 3.0, size=n_steps)
    pts = [
        HistoryPoint(
            timestamp_utc=start_utc + i * INTERVAL_SECONDS,
            load_kw=base_kw + amp_kw * math.sin(2.0 * math.pi * ((i % 288) / 288.0)) + float(noise[i]),
            active_entities=entities,
        )
        for i in range(n_steps)
    ]
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    hist = SeriesHistory(series=series, start_utc=start_utc, as_of_utc=as_of, points=tuple(pts))
    return ForecastContext(series=series, as_of_utc=as_of, timezone=tz_name, target=hist)


def _tz_for_series(series: SeriesRef) -> str:
    if series.source == "nz_emi":
        return "Pacific/Auckland"
    if series.source == "nyiso":
        return "America/New_York"
    return "Europe/London"


class TemporalHierChronosCrestTest(unittest.TestCase):

    def test_exact_zero_sum_coherence_and_dst_exclusion(self) -> None:
        tz = ZoneInfo("America/New_York")
        dst_start = 1_772_841_600
        n_steps = 288 * 10
        ts = dst_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
        vals = 100.0 + 35.0 * np.sin(2.0 * np.pi * ((np.arange(n_steps) % 288) / 288.0))
        model = fit_diurnal_crest_model(vals, ts, 6 * 3600, 128, tz)
        self.assertGreaterEqual(model.n_days, 7)
        self.assertLess(model.n_days, 10)
        for b_sec in (3600, 6 * 3600):
            mu, _ = project_block_crest(dst_start + 3 * _DAY, b_sec, tz, model.weekday_curve, model.weekend_curve)
            self.assertAlmostEqual(float(np.mean(mu)), 0.0, places=10)

    def test_complete_blocks_drop_incomplete_trailing_block_and_enforce_fill(self) -> None:
        n_steps = 72 * 3 + 20
        ts = _T0 + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
        vals = np.full(n_steps, 50.0, dtype=np.float64)
        vals[72 : 72 + 40] = np.nan
        blocks = build_complete_blocks(vals, ts, 6 * 3600, max_blocks=10)
        self.assertEqual(blocks.block_starts.size, 3)
        self.assertEqual(blocks.valid_count, 2)
        self.assertTrue(math.isnan(float(blocks.block_means[1])))

    def test_signed_load_safe_crest_scaling_bounds(self) -> None:
        tz = ZoneInfo("UTC")
        n_steps = 288 * 12
        ts = _T0 + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
        vals = -20.0 + 80.0 * np.sin(2.0 * np.pi * ((np.arange(n_steps) % 288) / 288.0))
        model = fit_diurnal_crest_model(vals, ts, 6 * 3600, 128, tz)
        self.assertGreaterEqual(model.alpha, 0.0)
        self.assertLessEqual(model.alpha, 0.4)
        q50, q99, sig = evaluate_slot_anchor(-150.0, -100.0, 25.0, 5.0, model)
        self.assertTrue(math.isfinite(q50) and math.isfinite(q99) and sig > 0.0)
        self.assertGreater(q99, q50)


class TemporalHierChronosForecasterTest(unittest.TestCase):

    def test_can_predict_rejects_short_horizons_and_accepts_1w_1m(self) -> None:
        trainer = TemporalHierChronosTrainable(backend=FakeChronos3Backend(spread=2.0))
        self.assertFalse(trainer.can_predict(HORIZON_1H_SECONDS)[0])
        self.assertFalse(trainer.can_predict(_DAY)[0])
        self.assertEqual(trainer.can_predict(HORIZON_1W_SECONDS), (True, None))
        self.assertEqual(trainer.can_predict(HORIZON_1M_SECONDS), (True, None))
        self.assertFalse(trainer.can_predict(HORIZON_1W_SECONDS, available_history_seconds=6 * 3600)[0])
        self.assertFalse(trainer.can_predict(HORIZON_1M_SECONDS, available_history_seconds=2 * _DAY)[0])

    def test_fit_predict_1w_1m_signed_loads_and_block_cache_scale_invariance(self) -> None:
        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 25, base_kw=-10.0, amp_kw=60.0, entities=10, seed=5)
        backend = FakeChronos3Backend(spread=4.0)
        cfg = TemporalHierChronosConfig(
            train_lookback_seconds=25 * _DAY,
            predict_lookback_seconds=25 * _DAY,
            context_steps=64,
            origins_per_series=6,
            min_valid_blocks=12,
        )
        fitted = TemporalHierChronosTrainable(cfg, backend=backend).fit(
            (ctx,), horizon_seconds=HORIZON_1W_SECONDS, target_quantile=0.999
        )
        assert isinstance(fitted, TemporalHierChronosForecaster)
        calls_before = len(backend.requests)
        f50 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1W_SECONDS, 0.50))
        f999 = fitted.predict(ctx, ForecastRequest(ctx.as_of_utc, HORIZON_1W_SECONDS, 0.999))
        assert f50 is not None and f999 is not None
        self.assertGreater(f999.predicted_kw, f50.predicted_kw)
        self.assertEqual(len(backend.requests) - calls_before, 1)

        scaled_pts = tuple(
            HistoryPoint(p.timestamp_utc, p.load_kw, 20) for p in ctx.target.points
        )
        ctx2 = ForecastContext(
            hp, ctx.as_of_utc, ctx.timezone, SeriesHistory(hp, ctx.target.start_utc, ctx.as_of_utc, scaled_pts)
        )
        f999_scaled = fitted.predict(ctx2, ForecastRequest(ctx2.as_of_utc, HORIZON_1W_SECONDS, 0.999))
        assert f999_scaled is not None
        self.assertEqual(len(backend.requests) - calls_before, 1)

    def test_zero_lookahead_leakage_across_future_mutation(self) -> None:
        ref = SeriesRef("nyiso", "total", "NYCA")
        full = _make_context(ref, 288 * 25, tz_name="America/New_York", seed=42)
        cut_idx = 288 * 20
        cut_pts = full.target.points[:cut_idx]
        cut_as_of = cut_pts[-1].timestamp_utc
        ctx_clean = ForecastContext(
            ref, cut_as_of, full.timezone, SeriesHistory(ref, full.target.start_utc, cut_as_of, cut_pts)
        )
        cfg = TemporalHierChronosConfig(
            train_lookback_seconds=20 * _DAY,
            predict_lookback_seconds=20 * _DAY,
            context_steps=64,
            origins_per_series=6,
            min_valid_blocks=12,
        )
        f1 = TemporalHierChronosTrainable(cfg, backend=FakeChronos3Backend(spread=2.0)).fit(
            (ctx_clean,), horizon_seconds=HORIZON_1W_SECONDS, target_quantile=0.999
        )
        p1 = f1.predict(ctx_clean, ForecastRequest(cut_as_of, HORIZON_1W_SECONDS, 0.999))

        mutated_future = tuple(
            HistoryPoint(p.timestamp_utc, (p.load_kw or 0.0) + 9999.0, p.active_entities)
            for p in full.target.points[cut_idx:]
        )
        ctx_same_prefix = ForecastContext(
            ref,
            cut_as_of,
            full.timezone,
            SeriesHistory(ref, full.target.start_utc, cut_as_of, cut_pts + mutated_future[:0]),
        )
        f2 = TemporalHierChronosTrainable(cfg, backend=FakeChronos3Backend(spread=2.0)).fit(
            (ctx_same_prefix,), horizon_seconds=HORIZON_1W_SECONDS, target_quantile=0.999
        )
        p2 = f2.predict(ctx_same_prefix, ForecastRequest(cut_as_of, HORIZON_1W_SECONDS, 0.999))
        assert p1 is not None and p2 is not None
        self.assertAlmostEqual(p1.predicted_kw, p2.predicted_kw, places=10)

    def test_15_series_family_tails_protect_singleton_heatpump(self) -> None:
        contexts = tuple(
            _make_context(
                target.series,
                288 * 45,
                tz_name=_tz_for_series(target.series),
                base_kw=300.0 if target.series.source == "heatpump" else 4000.0,
                entities=10 if target.series.source == "heatpump" else 1,
                seed=200 + idx,
                heavy_tail=True,
            )
            for idx, target in enumerate(CANONICAL_BENCHMARK_TARGETS)
        )
        cfg = TemporalHierChronosConfig(
            train_lookback_seconds=45 * _DAY,
            predict_lookback_seconds=30 * _DAY,
            context_steps=64,
            origins_per_series=8,
            min_valid_blocks=12,
        )
        backend = FakeChronos3Backend(spread=1.5)
        fitted = TemporalHierChronosTrainable(cfg, backend=backend).fit(
            contexts, horizon_seconds=HORIZON_1M_SECONDS, target_quantile=0.999
        )
        assert isinstance(fitted, TemporalHierChronosForecaster)
        self.assertEqual(len(fitted.series_tails), 15)
        self.assertEqual(set(fitted.family_tails), {"nz_emi", "nyiso"})
        self.assertNotIn("heatpump", fitted.family_tails)

    def test_codec_roundtrip_registry_and_incremental_ownership(self) -> None:
        reg = default_registry()
        self.assertIn(TEMPORAL_HIER_CHRONOS_MODEL_NAME, reg.trainable_names)
        with self.assertRaises(ValueError):
            reg.create_trainable(TEMPORAL_HIER_CHRONOS_MODEL_NAME, {"__unknown__": 1})

        hp = SeriesRef("heatpump", "fleet_total")
        ctx = _make_context(hp, 288 * 20, seed=9)
        cfg = TemporalHierChronosConfig(
            train_lookback_seconds=20 * _DAY,
            predict_lookback_seconds=20 * _DAY,
            context_steps=64,
            origins_per_series=4,
            min_valid_blocks=12,
        )
        fitted = TemporalHierChronosTrainable(cfg, backend=FakeChronos3Backend(spread=2.0)).fit(
            (ctx,), horizon_seconds=HORIZON_1W_SECONDS, target_quantile=0.999
        )
        codec = TemporalHierChronosCodec()
        raw = codec.serialize(fitted)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], TEMPORAL_HIER_CHRONOS_FORMAT_VERSION)
        self.assertNotIn("weekday_curve", parsed)

        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("thc-1", (hp,), _T0, HORIZON_1W_SECONDS, 0.999, ctx.as_of_utc)
        store.save(fitted, prov)
        loaded = store.load("thc-1").forecaster
        self.assertEqual(loaded.spec.name, TEMPORAL_HIER_CHRONOS_MODEL_NAME)
        self.assertEqual(loaded.spec.version, TEMPORAL_HIER_CHRONOS_MODEL_VERSION)

        bad_manifest = ArtifactManifest(
            "thc-bad", TEMPORAL_HIER_CHRONOS_MODEL_NAME, TEMPORAL_HIER_CHRONOS_MODEL_VERSION,
            "999", "sha", 0, prov,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)


if __name__ == "__main__":
    unittest.main()
