from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import unittest

import numpy as np
from numpy.typing import NDArray
from scipy import special

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import ForecasterCodec
from forecasting.baselines.moirai import (
    DEFAULT_MOIRAI_QUANTILES,
    MOIRAI_CODEC_SCHEMA_VERSION,
    MOIRAI_FORMAT_VERSION,
    MOIRAI_MODEL_NAME,
    MOIRAI_MODEL_VERSION,
    MOIRAI_OPTIONAL_DEPENDENCIES,
    MoiraiCodec,
    MoiraiConfig,
    MoiraiForecaster,
    Uni2tsMoiraiBackend,
    resolve_target_quantile,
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
from forecasting.tests.fakes import FakeMoiraiBackend

T0 = 1_764_547_200
REF = SeriesRef("heatpump", "fleet_total")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int], float | None],
    *,
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF,
) -> ForecastContext:
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(i)
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = entities_fn(i) if entities_fn is not None else 10
            pts.append(HistoryPoint(ts, float(val), ent))
    as_of = start_utc + (n_steps - 1) * INTERVAL_SECONDS
    return ForecastContext(ref, as_of, "UTC", SeriesHistory(ref, start_utc, as_of, tuple(pts)))


class MoiraiTailAndGridTest(unittest.TestCase):
    def test_config_validation_and_from_dict_guards(self) -> None:
        cfg = MoiraiConfig()
        self.assertEqual(MoiraiConfig.from_dict(cfg.to_dict()), cfg)
        for bad in (
            dict(model_id=""), dict(model_id=" padded "), dict(context_steps=0), dict(context_steps=True),
            dict(max_staleness_seconds=-300), dict(max_staleness_seconds=150), dict(context_steps=4, max_staleness_seconds=1200),
            dict(min_history_points=0), dict(context_steps=8, min_history_points=9),
            dict(normalize_by_active_entities=1), dict(tail_df=2.0), dict(tail_df=math.nan),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MoiraiConfig(**bad)
        bad_payloads: tuple[object, ...] = ("not_a_dict", {"model_id": "x"}, {**cfg.to_dict(), "extra": 1})
        for bad_payload in bad_payloads:
            with self.assertRaises(ValueError):
                MoiraiConfig.from_dict(bad_payload)  # type: ignore[arg-type]

    def test_dense_grid_caps_4096_preserves_nans_signed_loads_and_normalizes_entities(self) -> None:
        n_steps = 4120
        ctx = _make_context(
            T0, n_steps, lambda i: None if i in (4110, 4111) else -50.0 + 0.1 * i,
            entities_fn=lambda i: 5 if i < 4000 else 10,
        )
        as_of = ctx.as_of_utc
        backend = FakeMoiraiBackend()
        model = MoiraiForecaster(backend=backend)
        fc = model.predict(ctx, ForecastRequest(origin_utc=as_of, horizon_seconds=3600, target_quantile=0.5))
        assert fc is not None
        self.assertEqual(fc.model_name, MOIRAI_MODEL_NAME)
        self.assertEqual(fc.model_version, MOIRAI_MODEL_VERSION)
        self.assertEqual(len(backend.calls), 1)
        series, h_steps, model_id, ctx_len = backend.calls[0]
        self.assertEqual(series.size, 4096)
        self.assertEqual(ctx_len, 4096)
        self.assertEqual(h_steps, 12)
        self.assertEqual(model_id, model.config.model_id)
        self.assertTrue(np.isnan(series[-10]))
        self.assertTrue(np.isnan(series[-9]))
        self.assertAlmostEqual(series[-1], (-50.0 + 0.1 * (n_steps - 1)) / 10.0)
        self.assertEqual(fc.metadata_dict["context_steps"], "4096")
        self.assertEqual(fc.metadata_dict["valid_points"], "4094")

        raw_backend = FakeMoiraiBackend(
            fixed_quantiles=(DEFAULT_MOIRAI_QUANTILES, [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0]),
        )
        unnorm = MoiraiForecaster(normalize_by_active_entities=False, backend=raw_backend)
        norm = MoiraiForecaster(normalize_by_active_entities=True, backend=raw_backend)
        short_ctx = _make_context(T0, 20, lambda i: -20.0 - i, entities_fn=lambda _i: 4)
        req = ForecastRequest(origin_utc=short_ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.5)
        fc_unnorm = unnorm.predict(short_ctx, req)
        fc_norm = norm.predict(short_ctx, req)
        assert fc_unnorm is not None and fc_norm is not None
        self.assertAlmostEqual(fc_unnorm.predicted_kw, 18.0)
        self.assertAlmostEqual(fc_norm.predicted_kw, 72.0)
        self.assertAlmostEqual(raw_backend.calls[0][0][-1], -39.0)
        self.assertAlmostEqual(raw_backend.calls[1][0][-1], -9.75)

    def test_abstains_on_staleness_insufficient_history_and_nonfinite_outputs(self) -> None:
        backend = FakeMoiraiBackend()
        model = MoiraiForecaster(max_staleness_seconds=600, min_history_points=12, backend=backend)

        empty_ctx = ForecastContext(REF, T0, "UTC", SeriesHistory(REF, T0 + 300, T0, ()))
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=T0)))

        short_ctx = _make_context(T0, 11, lambda i: 10.0 + i)
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(origin_utc=short_ctx.as_of_utc)))

        stale_ctx = _make_context(T0, 20, lambda i: None if i >= 17 else 10.0 + i)
        self.assertIsNone(model.predict(stale_ctx, ForecastRequest(origin_utc=stale_ctx.as_of_utc)))
        self.assertEqual(len(backend.calls), 0)

        nan_backend = FakeMoiraiBackend(
            fixed_quantiles=(DEFAULT_MOIRAI_QUANTILES, [1.0, 2.0, 3.0, 4.0, math.nan, 6.0, 7.0, 8.0, 9.0]),
        )
        ok_ctx = _make_context(T0, 20, lambda i: 10.0 + i)
        nan_model = MoiraiForecaster(backend=nan_backend)
        self.assertIsNone(nan_model.predict(ok_ctx, ForecastRequest(origin_utc=ok_ctx.as_of_utc)))

        bad_outputs: tuple[tuple[tuple[float, ...], list[float]], ...] = (
            ((), []), ((0.5, 0.5), [1.0, 2.0]), ((0.0, 0.5), [1.0, 2.0]), ((0.1, 0.5, 0.9), [1.0, 2.0]),
        )
        for bad_levels, bad_vals in bad_outputs:
            bad_model = MoiraiForecaster(backend=FakeMoiraiBackend(fixed_quantiles=(bad_levels, bad_vals)))
            with self.assertRaises(ValueError):
                bad_model.predict(ok_ctx, ForecastRequest(origin_utc=ok_ctx.as_of_utc))

    def test_zero_lookahead_rejects_future_context_and_pads_lagged_origin(self) -> None:
        backend = FakeMoiraiBackend()
        model = MoiraiForecaster(max_staleness_seconds=900, min_history_points=12, backend=backend)
        ctx = _make_context(T0, 15, lambda i: 50.0 + i)
        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc - 300))

        lagged_origin = ctx.as_of_utc + 600
        fc = model.predict(ctx, ForecastRequest(origin_utc=lagged_origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc is not None
        series = backend.calls[0][0]
        self.assertEqual(series.size, 17)
        self.assertTrue(np.isnan(series[-1]))
        self.assertTrue(np.isnan(series[-2]))
        self.assertTrue(np.isfinite(series[-3]))
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")

    def test_linear_interpolation_quantile_crossing_and_student_t_extrapolation(self) -> None:
        levels = np.asarray(DEFAULT_MOIRAI_QUANTILES, dtype=np.float64)
        mu, sigma, df = 120.0, 15.0, 4.0
        exact_t = mu + sigma * special.stdtrit(df, levels)

        for q in (0.1, 0.25, 0.5, 0.75, 0.9):
            val, mode = resolve_target_quantile(levels, exact_t, q, df)
            self.assertEqual(mode, "linear")
            self.assertAlmostEqual(val, float(np.interp(q, levels, exact_t)), places=10)

        for q in (0.95, 0.99, 0.999):
            val, mode = resolve_target_quantile(levels, exact_t, q, df)
            self.assertEqual(mode, "student_t_upper")
            self.assertAlmostEqual(val, mu + sigma * float(special.stdtrit(df, q)), places=9)

        val_lo, mode_lo = resolve_target_quantile(levels, exact_t, 0.01, df)
        self.assertEqual(mode_lo, "student_t_lower")
        self.assertAlmostEqual(val_lo, mu + sigma * float(special.stdtrit(df, 0.01)), places=9)

        skewed = np.array([80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 145.0], dtype=np.float64)
        pred_skew, _ = resolve_target_quantile(levels, skewed, 0.999, df)
        t80, t90, t999 = (float(special.stdtrit(df, q)) for q in (0.8, 0.9, 0.999))
        expected_skew = 145.0 + ((145.0 - 115.0) / (t90 - t80)) * (t999 - t90)
        self.assertAlmostEqual(pred_skew, expected_skew, places=9)

        const = np.full_like(levels, 42.0)
        self.assertEqual(resolve_target_quantile(levels, const, 0.999, df), (42.0, "student_t_upper"))

        crossing_backend = FakeMoiraiBackend(
            fixed_quantiles=(DEFAULT_MOIRAI_QUANTILES, [10.0, 12.0, 11.0, 14.0, 15.0, 16.0, 17.0, 19.0, 18.0]),
        )
        ctx = _make_context(T0, 16, lambda i: 20.0 + i, entities_fn=lambda _i: 1)
        model = MoiraiForecaster(normalize_by_active_entities=False, backend=crossing_backend)
        preds = [
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, target_quantile=q))
            for q in (0.05, 0.1, 0.5, 0.85, 0.9, 0.95, 0.999)
        ]
        vals = [p.predicted_kw for p in preds if p is not None]
        self.assertEqual(len(vals), 7)
        self.assertTrue(all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)))


@dataclass
class _TensorBox:
    arr: NDArray[np.float64]

    def detach(self) -> _TensorBox:
        return self

    def cpu(self) -> _TensorBox:
        return self

    def numpy(self) -> NDArray[np.float64]:
        return self.arr


@dataclass
class _RuntimeTorch:
    no_grad_calls: int = 0

    def no_grad(self) -> object:
        self.no_grad_calls += 1
        return nullcontext()


@dataclass
class _RuntimeModule:
    quantile_levels: tuple[float, ...] | None = None
    eval_calls: int = 0

    def to(self, device: str) -> _RuntimeModule:
        assert device == "cpu"
        return self

    def eval(self) -> _RuntimeModule:
        self.eval_calls += 1
        return self


@dataclass
class _RuntimeForecast:
    module: _RuntimeModule
    prediction_length: int
    context_length: int
    target_dim: int
    feat_dynamic_real_dim: int
    past_feat_dynamic_real_dim: int
    output: object = None

    def eval(self) -> _RuntimeForecast:
        return self

    def predict(self, past_target: list[NDArray[np.float32]]) -> object:
        assert len(past_target) == 1 and past_target[0].dtype == np.float32
        return self.output


class MoiraiCodecRegistryAndBackendTest(unittest.TestCase):
    def test_codec_utf8_json_roundtrip_store_persistence_and_rejections(self) -> None:
        codec = MoiraiCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        self.assertEqual(codec.model_name, MOIRAI_MODEL_NAME)
        self.assertEqual(codec.model_version, MOIRAI_MODEL_VERSION)
        self.assertEqual(codec.format_version, MOIRAI_FORMAT_VERSION)

        cfg = MoiraiConfig(context_steps=2048, max_staleness_seconds=1800, min_history_points=24, tail_df=3.8)
        model = MoiraiForecaster(config=cfg)
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed, {"schema_version": MOIRAI_CODEC_SCHEMA_VERSION, "config": cfg.to_dict()})

        manifest = ArtifactManifest(
            "m-1", MOIRAI_MODEL_NAME, MOIRAI_MODEL_VERSION, MOIRAI_FORMAT_VERSION,
            (REF,), T0, 3600, 0.999, HistorySpec(2048 * INTERVAL_SECONDS), T0, "a" * 64, len(raw),
        )
        restored = codec.deserialize(raw, manifest)
        self.assertEqual(restored.config, cfg)

        store = InMemoryForecasterStore(default_registry())
        store.save(model, ArtifactProvenance("moirai-art-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("moirai-art-1").forecaster
        assert isinstance(loaded, MoiraiForecaster)
        self.assertEqual(loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        for bad_bytes in (
            b"\xff\xfe",
            b"not-json",
            b"[]",
            json.dumps({"schema_version": 2, "config": cfg.to_dict()}).encode("utf-8"),
            json.dumps({"schema_version": 1, "config": cfg.to_dict(), "extra": 1}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_bytes, manifest)

    def test_registry_discovery_param_validation_and_constructor_guards(self) -> None:
        reg = default_registry()
        self.assertIn(MOIRAI_MODEL_NAME, reg.names)
        spec = reg.get_spec(MOIRAI_MODEL_NAME)
        self.assertEqual(spec.optional_dependencies, MOIRAI_OPTIONAL_DEPENDENCIES)
        self.assertEqual(spec.history.lookback_seconds, 4096 * INTERVAL_SECONDS)

        created = reg.create(MOIRAI_MODEL_NAME, {"tail_df": 4.2, "context_steps": 512})
        assert isinstance(created, MoiraiForecaster)
        self.assertEqual(created.config.tail_df, 4.2)
        self.assertEqual(created.config.context_steps, 512)
        with self.assertRaises(ValueError):
            reg.create(MOIRAI_MODEL_NAME, {"unknown_param": 1})
        with self.assertRaises(ValueError):
            MoiraiForecaster(config=MoiraiConfig(), tail_df=4.5)
        with self.assertRaises(TypeError):
            MoiraiForecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MoiraiForecaster(backend="bad")  # type: ignore[arg-type]

    def test_uni2ts_backend_raises_clear_import_error_when_optional_deps_missing(self) -> None:
        model = MoiraiForecaster()
        if model.spec.is_available:
            self.skipTest("optional torch/uni2ts dependencies are installed")
        ctx = _make_context(T0, 16, lambda i: 20.0 + i)
        with self.assertRaises(ImportError) as err:
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600))
        msg = str(err.exception)
        self.assertIn("torch", msg)
        self.assertIn("uni2ts", msg)

    def test_uni2ts_backend_caches_runtime_normalizes_layouts_and_handles_tensors(self) -> None:
        loads: list[str] = []
        torch_rt = _RuntimeTorch()
        mod_rt = _RuntimeModule(quantile_levels=(0.1, 0.5, 0.9))
        q_mat = np.array(
            [[[1.0, 2.0, 3.0, 3.5], [4.0, 5.0, 6.0, 6.5], [7.0, 8.0, 9.0, 9.5]]],
            dtype=np.float64,
        )
        outputs: list[object] = [_TensorBox(q_mat), q_mat[0].T, np.array([1.0, 2.0]), np.zeros((2, 2))]

        def make_forecast(**kwargs: object) -> _RuntimeForecast:
            return _RuntimeForecast(**kwargs, output=outputs.pop(0))  # type: ignore[arg-type]

        def loader(model_id: str) -> tuple[object, object, object]:
            loads.append(model_id)
            return torch_rt, make_forecast, mod_rt

        backend = Uni2tsMoiraiBackend(runtime_loader=loader)
        series = np.linspace(1.0, 16.0, 16, dtype=np.float64)
        lvls1, vals1 = backend.predict_quantiles(series, 4, model_id="m/small", context_length=16)
        lvls2, vals2 = backend.predict_quantiles(series, 4, model_id="m/small", context_length=16)
        self.assertEqual(loads, ["m/small"])
        self.assertEqual(torch_rt.no_grad_calls, 2)
        self.assertEqual(lvls1, (0.1, 0.5, 0.9))
        self.assertEqual(lvls2, (0.1, 0.5, 0.9))
        np.testing.assert_allclose(vals1, [3.5, 6.5, 9.5])
        np.testing.assert_allclose(vals2, [3.5, 6.5, 9.5])

        with self.assertRaises(ValueError):
            backend.predict_quantiles(series, 4, model_id="m/small", context_length=16)
        with self.assertRaises(ValueError):
            backend.predict_quantiles(series, 4, model_id="m/small", context_length=16)


if __name__ == "__main__":
    unittest.main()
