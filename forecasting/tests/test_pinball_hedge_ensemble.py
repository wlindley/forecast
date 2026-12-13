from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import json
import math
import time
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import ForecasterCodec
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.pinball_hedge_ensemble import (
    PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION,
    PINBALL_HEDGE_ENSEMBLE_MODEL_NAME,
    PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION,
    PinballHedgeEnsembleCodec,
    PinballHedgeEnsembleConfig,
    PinballHedgeEnsembleForecaster,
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.tests.fakes import StubOffsetForecaster

T0 = 1_764_547_200
DAY_SEC = 86_400
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", key="NZ")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, datetime], float | None],
    *,
    tz_name: str = "UTC",
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF_HP,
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


def _diurnal_wave(ts: int, dt: datetime, scale: float = 1.0, spike_mod: int = 0) -> float:
    slot = (dt.hour * 60 + dt.minute) // 5
    base = 100.0 + 25.0 * math.sin(2.0 * math.pi * slot / 288.0)
    if dt.weekday() >= 5:
        base *= 0.9
    if spike_mod > 0 and ((ts // INTERVAL_SECONDS) % spike_mod == 0):
        base += 15.0
    return base * scale


class PinballHedgeWeightingTest(unittest.TestCase):
    def test_higher_weight_shifts_to_lower_pinball_loss_member(self) -> None:
        n_steps = 4 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda ts, _dt: 100.0 + 5.0 * math.sin(2.0 * math.pi * (ts - T0) / DAY_SEC))
        m_good = StubOffsetForecaster("member_good", offset_kw=2.0)
        m_under = StubOffsetForecaster("member_under", offset_kw=-4.0)
        ensemble = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(
                members=("member_good", "member_under"),
                eval_window_seconds=3 * DAY_SEC,
                eval_stride_seconds=3600,
                decay_half_life_days=3.0,
                eta=3.0,
            ),
            member_forecasters=(m_good, m_under),
        )
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        fc = ensemble.predict(ctx, req)
        assert fc is not None
        w_good = float(fc.metadata_dict["weight_member_good"])
        w_under = float(fc.metadata_dict["weight_member_under"])
        self.assertAlmostEqual(w_good + w_under, 1.0, places=6)
        self.assertGreater(w_good, 0.8)
        self.assertLess(w_under, 0.2)
        p_good = m_good.predict(ctx, req)
        p_under = m_under.predict(ctx, req)
        assert p_good is not None and p_under is not None
        self.assertAlmostEqual(fc.predicted_kw, w_good * p_good.predicted_kw + w_under * p_under.predicted_kw, places=4)

    def test_exponential_decay_adapts_to_recent_regime_shift(self) -> None:
        n_steps = 8 * 288
        split_ts = T0 + 6 * DAY_SEC
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS

        def shifted(ts: int, _dt: datetime) -> float:
            step = (ts - T0) // 3600
            return 100.0 + (2.0 * step if ts >= split_ts else 0.0)

        ctx = _make_context(T0, n_steps, shifted)
        m_flat = StubOffsetForecaster("flat", offset_kw=0.1)
        m_high = StubOffsetForecaster("high", offset_kw=2.2)
        ensemble = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(
                members=("flat", "high"),
                eval_window_seconds=7 * DAY_SEC,
                eval_stride_seconds=3600,
                decay_half_life_days=1.0,
                eta=3.0,
            ),
            member_forecasters=(m_flat, m_high),
        )
        fc = ensemble.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertGreater(float(fc.metadata_dict["weight_high"]), float(fc.metadata_dict["weight_flat"]))

    def test_unit_scale_invariance_across_10kw_and_5mw(self) -> None:
        n_steps = 52 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ratio = 500_000.0
        ctx_small = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, scale=0.1, spike_mod=37), ref=REF_HP)
        ctx_large = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, scale=0.1 * ratio, spike_mod=37), ref=REF_NZ)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        ensemble = PinballHedgeEnsembleForecaster()
        fc_small = ensemble.predict(ctx_small, req)
        fc_large = ensemble.predict(ctx_large, req)
        assert fc_small is not None and fc_large is not None
        for member in ensemble.config.members:
            self.assertAlmostEqual(
                float(fc_small.metadata_dict[f"weight_{member}"]),
                float(fc_large.metadata_dict[f"weight_{member}"]),
                places=4,
            )
        self.assertAlmostEqual(fc_large.predicted_kw / fc_small.predicted_kw, ratio, places=2)

    def test_unit_scale_invariance_with_custom_proportional_members(self) -> None:
        n_steps = 4 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ratio = 500_000.0
        ctx_small = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, scale=0.1))
        ctx_large = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, scale=0.1 * ratio))
        m1 = StubOffsetForecaster("scaled_hi", scale_mult=1.15)
        m2 = StubOffsetForecaster("scaled_lo", scale_mult=0.90)
        cfg = PinballHedgeEnsembleConfig(members=("scaled_hi", "scaled_lo"), eval_window_seconds=2 * DAY_SEC)
        ensemble = PinballHedgeEnsembleForecaster(cfg, member_forecasters=(m1, m2))
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        fc_s = ensemble.predict(ctx_small, req)
        fc_l = ensemble.predict(ctx_large, req)
        assert fc_s is not None and fc_l is not None
        self.assertAlmostEqual(float(fc_s.metadata_dict["weight_scaled_hi"]), float(fc_l.metadata_dict["weight_scaled_hi"]), places=6)
        self.assertAlmostEqual(fc_l.predicted_kw / fc_s.predicted_kw, ratio, places=6)


class PinballHedgeAbstentionAndCausalityTest(unittest.TestCase):
    def test_partial_and_total_abstention_handling(self) -> None:
        n_steps = 3 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda _ts, _dt: 50.0)
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)

        m_ok = StubOffsetForecaster("ok_member", offset_kw=3.0)
        m_abs_cur = StubOffsetForecaster("abstain_cur", offset_kw=1.0, abstain_origins=frozenset({as_of}))
        ens_partial = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(members=("ok_member", "abstain_cur"), eval_window_seconds=DAY_SEC),
            member_forecasters=(m_ok, m_abs_cur),
        )
        fc_partial = ens_partial.predict(ctx, req)
        assert fc_partial is not None
        self.assertAlmostEqual(fc_partial.predicted_kw, 53.0, places=6)
        self.assertEqual(fc_partial.metadata_dict["weight_ok_member"], "1.000000")
        self.assertEqual(fc_partial.metadata_dict["weight_abstain_cur"], "0.000000")

        m_abs1 = StubOffsetForecaster("abs1", abstain_all=True)
        m_abs2 = StubOffsetForecaster("abs2", abstain_all=True)
        ens_all_abs = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(members=("abs1", "abs2"), eval_window_seconds=DAY_SEC),
            member_forecasters=(m_abs1, m_abs2),
        )
        self.assertIsNone(ens_all_abs.predict(ctx, req))

    def test_trailing_abstention_is_penalized_not_rewarded(self) -> None:
        n_steps = 4 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda ts, _dt: 100.0 + ((ts - T0) / 3600.0) * 5.0)
        trailing_origins = frozenset(as_of - 3600 - k * 3600 for k in range(24))
        m_steady = StubOffsetForecaster("steady", offset_kw=5.5)
        m_flaky = StubOffsetForecaster("flaky", offset_kw=5.0, abstain_origins=trailing_origins)
        ens = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(members=("steady", "flaky"), eval_window_seconds=2 * DAY_SEC),
            member_forecasters=(m_steady, m_flaky),
        )
        fc = ens.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertGreater(float(fc.metadata_dict["weight_steady"]), float(fc.metadata_dict["weight_flaky"]))

    def test_zero_lookahead_for_custom_and_default_members(self) -> None:
        n_steps = 52 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        seen: list[tuple[int, int]] = []
        m1 = StubOffsetForecaster("spy_a", offset_kw=1.0, seen_as_of=seen)
        m2 = StubOffsetForecaster("spy_b", offset_kw=2.0, seen_as_of=seen)
        short_ctx = _make_context(T0, 3 * 288, lambda _ts, _dt: 80.0)
        short_as_of = short_ctx.as_of_utc
        ens_custom = PinballHedgeEnsembleForecaster(
            PinballHedgeEnsembleConfig(members=("spy_a", "spy_b"), eval_window_seconds=DAY_SEC),
            member_forecasters=(m1, m2),
        )
        fc_custom = ens_custom.predict(short_ctx, ForecastRequest(origin_utc=short_as_of, horizon_seconds=3600))
        assert fc_custom is not None
        self.assertGreater(len(seen), 4)
        for origin_utc, max_pt_utc in seen:
            self.assertLessEqual(max_pt_utc, origin_utc)

        with self.assertRaises(ValueError):
            ens_custom.predict(short_ctx, ForecastRequest(origin_utc=short_as_of - 300, horizon_seconds=3600))

        early_steps = 45 * 288
        early_as_of = T0 + (early_steps - 1) * INTERVAL_SECONDS
        ctx_clean = _make_context(T0, early_steps, lambda ts, dt: _diurnal_wave(ts, dt, spike_mod=41))
        ctx_full_a = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, spike_mod=41))
        ctx_full_b = _make_context(
            T0, n_steps,
            lambda ts, dt: 99999.0 if ts > early_as_of else _diurnal_wave(ts, dt, spike_mod=41),
        )
        ens_default = PinballHedgeEnsembleForecaster()
        req_early = ForecastRequest(origin_utc=early_as_of, horizon_seconds=3600, target_quantile=0.999)
        fc_clean = ens_default.predict(ctx_clean, req_early)
        slice_a = ForecastContext(
            REF_HP, early_as_of, "UTC",
            SeriesHistory(REF_HP, T0, early_as_of, ctx_full_a.target.points[:early_steps]),
        )
        slice_b = ForecastContext(
            REF_HP, early_as_of, "UTC",
            SeriesHistory(REF_HP, T0, early_as_of, ctx_full_b.target.points[:early_steps]),
        )
        fc_a = ens_default.predict(slice_a, req_early)
        fc_b = ens_default.predict(slice_b, req_early)
        assert fc_clean is not None and fc_a is not None and fc_b is not None
        self.assertEqual(fc_clean.predicted_kw, fc_a.predicted_kw)
        self.assertEqual(fc_a.predicted_kw, fc_b.predicted_kw)
        self.assertEqual(fc_a.metadata, fc_b.metadata)

        fc_delayed = ens_default.predict(
            ctx_clean, ForecastRequest(origin_utc=early_as_of + 600, horizon_seconds=3600, target_quantile=0.999)
        )
        assert fc_delayed is not None
        self.assertTrue(math.isfinite(fc_delayed.predicted_kw))


class PinballHedgeLatencyCodecAndEdgeCasesTest(unittest.TestCase):
    def test_latency_budget_within_cpu_bounds(self) -> None:
        n_steps = 52 * 288
        as_of = T0 + (n_steps - 1) * INTERVAL_SECONDS
        ctx = _make_context(T0, n_steps, lambda ts, dt: _diurnal_wave(ts, dt, spike_mod=53))
        req = ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.999)
        ensemble = PinballHedgeEnsembleForecaster()
        warm = ensemble.predict(ctx, req)
        assert warm is not None
        timings_ms: list[float] = []
        for _ in range(7):
            t_start = time.process_time()
            fc = ensemble.predict(ctx, req)
            timings_ms.append((time.process_time() - t_start) * 1000.0)
            assert fc is not None
        self.assertLess(min(timings_ms), 50.0, f"Min predict CPU latency exceeded budget: {timings_ms}")

    def test_non_utc_dst_missing_gaps_negative_load_and_horizons(self) -> None:
        dst_start = 1_774_742_400
        n_steps = 45 * 288
        as_of = dst_start + (n_steps - 1) * INTERVAL_SECONDS

        def tricky(ts: int, dt: datetime) -> float | None:
            if (ts - dst_start) % (17 * INTERVAL_SECONDS) == 0 and ts < as_of - 7200:
                return None
            return -50.0 + _diurnal_wave(ts, dt, scale=0.4)

        ctx = _make_context(dst_start, n_steps, tricky, tz_name="Pacific/Auckland", ref=REF_NZ)
        ensemble = PinballHedgeEnsembleForecaster()
        for horizon in (300, 3600, 10800):
            for q in (0.5, 0.999):
                fc = ensemble.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=horizon, target_quantile=q))
                assert fc is not None
                self.assertTrue(math.isfinite(fc.predicted_kw))

        cold_ctx = _make_context(T0, 6, lambda _ts, _dt: 42.0)
        ens_pers = PinballHedgeEnsembleForecaster(members=("persistence",))
        fc_cold = ens_pers.predict(cold_ctx, ForecastRequest(origin_utc=cold_ctx.as_of_utc, horizon_seconds=3600))
        assert fc_cold is not None
        self.assertAlmostEqual(fc_cold.predicted_kw, 42.0, places=6)

        for days in (2, 3, 5):
            ctx_mw = _make_context(
                T0, days * 288, lambda ts, dt: _diurnal_wave(ts, dt, scale=40_000.0, spike_mod=47), ref=REF_NZ
            )
            fc_mw = ensemble.predict(ctx_mw, ForecastRequest(origin_utc=ctx_mw.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
            assert fc_mw is not None
            self.assertGreater(fc_mw.predicted_kw, 0.0)
            self.assertLess(fc_mw.predicted_kw, 20_000_000.0)

    def test_codec_round_trip_registry_and_validation(self) -> None:
        reg = default_registry()
        self.assertIn(PINBALL_HEDGE_ENSEMBLE_MODEL_NAME, reg.names)
        model = reg.create(
            PINBALL_HEDGE_ENSEMBLE_MODEL_NAME,
            {
                "members": ["diurnal_ratio", "seasonal_quantile"],
                "eval_window_seconds": 5 * DAY_SEC,
                "eval_stride_seconds": 1800,
                "decay_half_life_days": 2.5,
                "eta": 4.0,
            },
        )
        assert isinstance(model, PinballHedgeEnsembleForecaster)
        self.assertEqual(model.config.members, ("diurnal_ratio", "seasonal_quantile"))
        self.assertEqual(model.config.eval_window_seconds, 5 * DAY_SEC)

        codec = reg.get_codec(PINBALL_HEDGE_ENSEMBLE_MODEL_NAME, PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION)
        self.assertIsInstance(codec, ForecasterCodec)
        self.assertIsInstance(codec, PinballHedgeEnsembleCodec)
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION)

        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("hedge-rt-1", (REF_HP,), T0, 3600, 0.999, T0)
        store.save(model, prov)
        reloaded = store.load("hedge-rt-1").forecaster
        assert isinstance(reloaded, PinballHedgeEnsembleForecaster)
        self.assertEqual(reloaded.config, model.config)

        ctx = _make_context(T0, 48 * 288, lambda ts, dt: _diurnal_wave(ts, dt))
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(model.predict(ctx, req), reloaded.predict(ctx, req))

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "bad-1", PINBALL_HEDGE_ENSEMBLE_MODEL_NAME, PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION,
            "99", (REF_HP,), T0, 3600, 0.999, model.spec.history, T0, "0" * 64, 2,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        good_manifest = store.get_manifest("hedge-rt-1")
        with self.assertRaises(ValueError):
            codec.deserialize(b"{}", good_manifest)
        with self.assertRaises(ValueError):
            codec.deserialize(json.dumps({"format_version": "1", "config": {"bad": 1}}).encode("utf-8"), good_manifest)

    def test_config_and_constructor_validation_errors(self) -> None:
        bad_configs: list[dict[str, object]] = [
            {"members": ()},
            {"members": "diurnal_ratio"},
            {"members": ("diurnal_ratio", "diurnal_ratio")},
            {"members": ("pinball_hedge_ensemble",)},
            {"eval_window_seconds": 0},
            {"eval_window_seconds": 100},
            {"eval_stride_seconds": 0},
            {"eval_window_seconds": 3600, "eval_stride_seconds": 7200},
            {"decay_half_life_days": 0.0},
            {"decay_half_life_days": math.nan},
            {"eta": -1.0},
            {"eta": math.inf},
        ]
        for kwargs in bad_configs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PinballHedgeEnsembleConfig(**kwargs)  # type: ignore[arg-type]

        with self.assertRaises(KeyError):
            PinballHedgeEnsembleForecaster(members=("nonexistent_model",))
        with self.assertRaises(ValueError):
            PinballHedgeEnsembleForecaster(unknown_param=123)
        with self.assertRaises(TypeError):
            PinballHedgeEnsembleForecaster(config="not_a_config")  # type: ignore[arg-type]

        custom_reg = ForecasterRegistry()
        custom_reg.register(
            PersistenceForecaster().spec,
            lambda _p: PersistenceForecaster(),
        )
        ens_reg = PinballHedgeEnsembleForecaster(members=("persistence",), registry=custom_reg)
        self.assertEqual(ens_reg.config.members, ("persistence",))


if __name__ == "__main__":
    unittest.main()
