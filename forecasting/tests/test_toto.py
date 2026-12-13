from __future__ import annotations

from contextlib import nullcontext
import json
import math
import pathlib
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import special

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import Forecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.toto import (
    DEFAULT_CHECKPOINT_ID,
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    TOTO_FORMAT_VERSION,
    TOTO_MODEL_NAME,
    TOTO_MODEL_VERSION,
    LazyTotoBackend,
    TotoCodec,
    TotoConfig,
    TotoForecaster,
    extrapolate_toto_quantile,
    is_toto_available,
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.tests.fakes import FakeTotoBackend

T0 = 1_764_547_200
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _build_context(
    ref: SeriesRef,
    start_utc: int,
    values: list[float | None],
    entities: list[int] | None = None,
    *,
    as_of_utc: int | None = None,
) -> ForecastContext:
    end_utc = start_utc + (len(values) - 1) * INTERVAL_SECONDS if values else start_utc
    effective_as_of = end_utc if as_of_utc is None else as_of_utc
    pts: list[HistoryPoint] = []
    for idx, val in enumerate(values):
        ts = start_utc + idx * INTERVAL_SECONDS
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = 1 if entities is None else entities[idx]
            pts.append(HistoryPoint(ts, val, ent))
    return ForecastContext(ref, effective_as_of, "UTC", SeriesHistory(ref, start_utc, effective_as_of, tuple(pts)))


def _registry_with_toto() -> ForecasterRegistry:
    reg = ForecasterRegistry()
    reg.register_codec(TotoCodec())
    return reg


class TotoConfigAndCodecTest(unittest.TestCase):
    def test_defaults_spec_and_dict_roundtrip(self) -> None:
        cfg = TotoConfig()
        model = TotoForecaster(cfg)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, TOTO_MODEL_NAME)
        self.assertEqual(model.spec.version, TOTO_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, MAX_CONTEXT_STEPS * INTERVAL_SECONDS)
        self.assertEqual(cfg.checkpoint_id, DEFAULT_CHECKPOINT_ID)
        self.assertEqual(TotoConfig.from_dict(cfg.to_dict()), cfg)
        small = TotoConfig.from_dict({
            "checkpoint_id": "Datadog/Toto-2.0-4m",
            "context_steps": 512,
            "tail_df": 3.5,
            "device": "cuda:0",
            "decode_block_size": 768,
            "normalize_by_active_entities": False,
        })
        self.assertEqual(small.checkpoint_id, "Datadog/Toto-2.0-4m")
        self.assertEqual(small.decode_block_size, 768)
        with self.assertRaises(TypeError):
            TotoForecaster("bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TotoForecaster(backend="bad")  # type: ignore[arg-type]

    def test_config_rejects_invalid_values_and_unknown_keys(self) -> None:
        bad_cases: list[dict[str, object]] = [
            {"checkpoint_id": ""},
            {"checkpoint_id": "Datadog/Toto 2.0"},
            {"checkpoint_id": "Datadog/Toto\n2.0"},
            {"context_steps": 1},
            {"context_steps": MAX_CONTEXT_STEPS + 1},
            {"context_steps": True},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 150},
            {"min_valid_points": 1},
            {"context_steps": 10, "min_valid_points": 11},
            {"normalize_by_active_entities": 1},
            {"tail_df": 2.0},
            {"tail_df": 31.0},
            {"tail_df": math.nan},
            {"tail_df": math.inf},
            {"device": "tpu"},
            {"device": "cuda:abc"},
            {"decode_block_size": 0},
            {"decode_block_size": True},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TotoConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TotoConfig.from_dict({"unknown_key": 1})
        with self.assertRaises(ValueError):
            TotoConfig.from_dict("not_a_mapping")  # type: ignore[arg-type]

    def test_codec_json_roundtrip_stores_and_error_guards(self) -> None:
        cfg = TotoConfig(
            checkpoint_id="Datadog/Toto-2.0-4m",
            context_steps=256,
            max_staleness_seconds=1800,
            min_valid_points=8,
            normalize_by_active_entities=False,
            tail_df=4.5,
            device="mps",
            decode_block_size=128,
        )
        model = TotoForecaster(cfg, backend=FakeTotoBackend())
        codec = TotoCodec()
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], TOTO_FORMAT_VERSION)
        self.assertEqual(parsed["config"], cfg.to_dict())

        prov = ArtifactProvenance("toto-v1", (REF_HP,), T0, 3600, 0.999, T0)
        mem_store = InMemoryForecasterStore(_registry_with_toto())
        manifest = mem_store.save(model, prov)
        loaded_mem = mem_store.load("toto-v1").forecaster
        assert isinstance(loaded_mem, TotoForecaster)
        self.assertEqual(loaded_mem.config, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            disk_store = LocalForecasterStore(pathlib.Path(tmp), _registry_with_toto())
            disk_store.save(model, prov)
            loaded_disk = disk_store.load("toto-v1").forecaster
            assert isinstance(loaded_disk, TotoForecaster)
            self.assertEqual(loaded_disk.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "toto-bad", TOTO_MODEL_NAME, TOTO_MODEL_VERSION, "2", (REF_HP,),
            T0, 3600, 0.999, HistorySpec(3600), T0, manifest.payload_sha256, manifest.payload_bytes,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_payload in (
            b"[]",
            json.dumps({"format_version": "9", "config": cfg.to_dict()}).encode("utf-8"),
            json.dumps({"format_version": TOTO_FORMAT_VERSION, "config": {"checkpoint_id": "x"}}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)


class TotoExtrapolationAndForecastTest(unittest.TestCase):
    def test_heavy_tail_student_t_recovery_monotonicity_skew_and_crossing(self) -> None:
        mu, sigma, df = 120.0, 15.0, 4.0
        exact_t = np.array([mu + sigma * float(special.stdtrit(df, q)) for q in NATIVE_QUANTILES], dtype=np.float64)

        q999, is_tail = extrapolate_toto_quantile(exact_t, 0.999, df)
        self.assertTrue(is_tail)
        self.assertAlmostEqual(q999, mu + sigma * float(special.stdtrit(df, 0.999)), places=9)

        gauss_sigma = (exact_t[8] - exact_t[4]) / float(special.ndtri(0.9))
        gauss_q999 = exact_t[8] + gauss_sigma * (float(special.ndtri(0.999)) - float(special.ndtri(0.9)))
        self.assertGreater(q999, gauss_q999)

        q001, is_low_tail = extrapolate_toto_quantile(exact_t, 0.001, df)
        self.assertTrue(is_low_tail)
        self.assertAlmostEqual(q001, mu + sigma * float(special.stdtrit(df, 0.001)), places=9)

        q50, mid_tail = extrapolate_toto_quantile(exact_t, 0.5, df)
        self.assertFalse(mid_tail)
        self.assertAlmostEqual(q50, mu, places=9)

        q85, mid_tail2 = extrapolate_toto_quantile(exact_t, 0.85, df)
        self.assertFalse(mid_tail2)
        self.assertAlmostEqual(q85, 0.5 * (exact_t[7] + exact_t[8]), places=9)

        grid_q = [0.001, 0.05, 0.1, 0.25, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999]
        vals = [extrapolate_toto_quantile(exact_t, q, df)[0] for q in grid_q]
        self.assertEqual(vals, sorted(vals))
        self.assertAlmostEqual(extrapolate_toto_quantile(exact_t, 0.9 + 1e-12, df)[0], exact_t[8], places=6)

        skewed = np.array([80.0, 85.0, 90.0, 95.0, 100.0, 102.0, 104.0, 106.0, 130.0], dtype=np.float64)
        q999_skew, _ = extrapolate_toto_quantile(skewed, 0.999, df)
        t_80, t_90, t_999 = float(special.stdtrit(df, 0.8)), float(special.stdtrit(df, 0.9)), float(special.stdtrit(df, 0.999))
        expected_skew = 130.0 + ((130.0 - 106.0) / (t_90 - t_80)) * (t_999 - t_90)
        self.assertAlmostEqual(q999_skew, expected_skew, places=9)

        crossed = exact_t[::-1].copy()
        self.assertAlmostEqual(extrapolate_toto_quantile(crossed, 0.999, df)[0], q999, places=9)

        const_q = np.full(9, 42.0, dtype=np.float64)
        self.assertEqual(extrapolate_toto_quantile(const_q, 0.999, df), (42.0, True))
        self.assertEqual(extrapolate_toto_quantile(const_q, 0.001, df), (42.0, True))

        with self.assertRaises(ValueError):
            extrapolate_toto_quantile(np.ones(8, dtype=np.float64), 0.999, df)
        with self.assertRaises(ValueError):
            extrapolate_toto_quantile(np.array([math.nan] + [1.0] * 8, dtype=np.float64), 0.999, df)

    def test_grid_masking_clamping_staleness_and_entity_normalization(self) -> None:
        vals: list[float | None] = [None, None] + [100.0 + i for i in range(40)]
        vals[20] = None
        vals[21] = None
        vals[-1] = None
        vals[-2] = None
        ents = [0 if v is None else (2 if i < 25 else 4) for i, v in enumerate(vals)]
        ctx = _build_context(REF_HP, T0, vals, ents)
        origin = ctx.as_of_utc
        fixed = np.array([18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 27.0], dtype=np.float64)
        backend = FakeTotoBackend(fixed_quantiles=fixed)
        cfg = TotoConfig(context_steps=30, min_valid_points=10, tail_df=4.0, decode_block_size=256)
        model = TotoForecaster(cfg, backend=backend)

        fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(len(backend.calls), 1)
        call = backend.calls[0]
        self.assertEqual(call.values.size, 30)
        self.assertTrue(bool(call.valid_mask[0]))
        self.assertTrue(bool(call.valid_mask[-1]))
        self.assertFalse(bool(call.valid_mask[10]))
        self.assertFalse(bool(call.valid_mask[11]))
        self.assertEqual(float(call.values[10]), 0.0)
        self.assertEqual(float(call.values[11]), 0.0)
        self.assertEqual(call.horizon_steps, 14)
        self.assertEqual(call.checkpoint_id, DEFAULT_CHECKPOINT_ID)
        self.assertEqual(call.decode_block_size, 256)
        self.assertAlmostEqual(float(call.values[-1]), float(vals[-3] or 0.0) / 4.0, places=5)

        expected_unit, _ = extrapolate_toto_quantile(fixed, 0.999, 4.0)
        self.assertAlmostEqual(fc.predicted_kw, expected_unit * 4.0, places=6)
        meta = fc.metadata_dict
        self.assertEqual(meta["staleness_seconds"], "600")
        self.assertEqual(meta["tail_extrapolated"], "1")
        self.assertEqual(meta["anchor_active_entities"], "4")
        self.assertEqual(meta["checkpoint_id"], DEFAULT_CHECKPOINT_ID)

        lead_ctx = _build_context(REF_HP, T0, [None, None, None] + [50.0] * 14)
        lead_backend = FakeTotoBackend(fixed_quantiles=fixed)
        TotoForecaster(TotoConfig(context_steps=30, min_valid_points=10), backend=lead_backend).predict(
            lead_ctx, ForecastRequest(lead_ctx.as_of_utc)
        )
        self.assertEqual(lead_backend.calls[0].values.size, 14)
        self.assertTrue(bool(lead_backend.calls[0].valid_mask.all()))

        long_ctx = _build_context(REF_HP, T0, [20.0 + (i % 10) for i in range(MAX_CONTEXT_STEPS + 100)])
        long_backend = FakeTotoBackend(fixed_quantiles=fixed)
        TotoForecaster(backend=long_backend).predict(long_ctx, ForecastRequest(long_ctx.as_of_utc))
        self.assertEqual(long_backend.calls[0].values.size, MAX_CONTEXT_STEPS)

        raw_backend = FakeTotoBackend(fixed_quantiles=fixed)
        raw_model = TotoForecaster(
            TotoConfig(context_steps=30, min_valid_points=10, normalize_by_active_entities=False),
            backend=raw_backend,
        )
        fc_raw = raw_model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_raw is not None
        self.assertAlmostEqual(fc_raw.predicted_kw, 22.0, places=6)
        self.assertEqual(fc_raw.metadata_dict["tail_extrapolated"], "0")
        self.assertAlmostEqual(float(raw_backend.calls[0].values[-1]), float(vals[-3] or 0.0), places=5)

        neg_ctx = _build_context(REF_NZ, T0, [-50.0 - i for i in range(15)], [5] * 15)
        neg_backend = FakeTotoBackend()
        fc_neg = TotoForecaster(TotoConfig(min_valid_points=10), backend=neg_backend).predict(
            neg_ctx, ForecastRequest(neg_ctx.as_of_utc, 3600, 0.5)
        )
        assert fc_neg is not None
        self.assertLess(fc_neg.predicted_kw, 0.0)

    def test_abstentions_lookahead_and_backend_output_guards(self) -> None:
        backend = FakeTotoBackend()
        model = TotoForecaster(TotoConfig(max_staleness_seconds=600, min_valid_points=10), backend=backend)

        empty_ctx = _build_context(REF_HP, T0, [None, None, None])
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(empty_ctx.as_of_utc)))

        short_ctx = _build_context(REF_HP, T0, [10.0] * 9)
        self.assertIsNone(model.predict(short_ctx, ForecastRequest(short_ctx.as_of_utc)))

        stale_ctx = _build_context(REF_HP, T0, [10.0] * 12 + [None, None, None])
        self.assertIsNone(model.predict(stale_ctx, ForecastRequest(stale_ctx.as_of_utc)))

        valid_ctx = _build_context(REF_HP, T0, [10.0 + i for i in range(15)])
        with self.assertRaises(ValueError):
            model.predict(valid_ctx, ForecastRequest(valid_ctx.as_of_utc - INTERVAL_SECONDS))
        self.assertEqual(backend.calls, [])

        nan_model = TotoForecaster(
            TotoConfig(min_valid_points=5),
            backend=FakeTotoBackend(fixed_quantiles=np.array([math.nan] + [1.0] * 8, dtype=np.float64)),
        )
        self.assertIsNone(nan_model.predict(valid_ctx, ForecastRequest(valid_ctx.as_of_utc)))

        bad_shape_model = TotoForecaster(
            TotoConfig(min_valid_points=5),
            backend=FakeTotoBackend(fixed_quantiles=np.ones((5, 12), dtype=np.float64)),
        )
        with self.assertRaises(RuntimeError):
            bad_shape_model.predict(valid_ctx, ForecastRequest(valid_ctx.as_of_utc))


class LazyTotoBackendAndRegistryTest(unittest.TestCase):
    def test_missing_optional_dependency_raises_clear_import_error_and_registry_contract(self) -> None:
        reg = default_registry()
        self.assertIn(TOTO_MODEL_NAME, reg.names)
        created = reg.create(TOTO_MODEL_NAME, {"checkpoint_id": "Datadog/Toto-2.0-4m"})
        assert isinstance(created, TotoForecaster)
        self.assertEqual(created.config.checkpoint_id, "Datadog/Toto-2.0-4m")

        if not is_toto_available():
            self.assertFalse(reg.is_available(TOTO_MODEL_NAME))
            self.assertNotIn(TOTO_MODEL_NAME, reg.available_names)
            ctx = _build_context(REF_HP, T0, [10.0 + i for i in range(15)])
            with self.assertRaises(ImportError) as err:
                created.predict(ctx, ForecastRequest(ctx.as_of_utc))
            self.assertIn("torch", str(err.exception))
            self.assertIn("toto-models", str(err.exception))

        with self.assertRaises(TypeError):
            LazyTotoBackend(import_fn="bad")  # type: ignore[arg-type]

        def fail_import(name: str) -> object:
            raise ModuleNotFoundError(f"No module named {name!r}")

        with self.assertRaises(ImportError) as exc_ctx:
            LazyTotoBackend(import_fn=fail_import).predict_quantiles(
                np.ones(12, dtype=np.float32),
                np.ones(12, dtype=np.bool_),
                horizon_steps=12,
                checkpoint_id=DEFAULT_CHECKPOINT_ID,
                device="cpu",
                decode_block_size=None,
            )
        self.assertIn("toto-models", str(exc_ctx.exception))

    def test_lazy_backend_tensor_wiring_caching_and_shape_handling(self) -> None:
        load_calls: list[str] = []
        forecast_calls: list[tuple[dict[str, np.ndarray], dict[str, object]]] = []
        next_output: list[np.ndarray] = [
            np.broadcast_to(np.arange(9, dtype=np.float64)[:, None, None, None], (9, 1, 1, 6)).copy()
        ]

        class _LoadedModel:
            def to(self, _dev: object) -> _LoadedModel:
                return self

            def eval(self) -> _LoadedModel:
                return self

            def forecast(self, inputs: dict[str, np.ndarray], **kwargs: object) -> SimpleNamespace:
                forecast_calls.append((inputs, kwargs))
                arr = next_output[0]
                return SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: arr)))

        torch_mod = SimpleNamespace(
            float32=np.float32,
            bool=np.bool_,
            long=np.int64,
            device=lambda d: d,
            as_tensor=lambda data, dtype=None, device=None: np.asarray(data, dtype=dtype),
            zeros=lambda shape, dtype=None, device=None: np.zeros(shape, dtype=dtype),
            inference_mode=nullcontext,
        )
        def _from_pretrained(cid: str) -> _LoadedModel:
            load_calls.append(cid)
            return _LoadedModel()

        toto2_mod = SimpleNamespace(Toto2Model=SimpleNamespace(from_pretrained=_from_pretrained))
        modules = {"torch": torch_mod, "toto2": toto2_mod}
        backend = LazyTotoBackend(import_fn=modules.__getitem__)

        vals = np.array([1.0, math.nan, 3.0, 4.0], dtype=np.float32)
        mask = np.array([True, False, True, True], dtype=np.bool_)
        out1 = backend.predict_quantiles(
            vals, mask, horizon_steps=6, checkpoint_id=DEFAULT_CHECKPOINT_ID, device="cpu", decode_block_size=512
        )
        self.assertEqual(out1.shape, (9, 6))
        self.assertEqual(load_calls, [DEFAULT_CHECKPOINT_ID])
        inputs1, kwargs1 = forecast_calls[0]
        self.assertEqual(inputs1["target"].shape, (1, 1, 4))
        self.assertEqual(float(inputs1["target"][0, 0, 1]), 0.0)
        self.assertTrue(kwargs1["has_missing_values"])
        self.assertEqual(kwargs1["decode_block_size"], 512)

        next_output[0] = np.ones((9, 1, 4), dtype=np.float64)
        out2 = backend.predict_quantiles(
            np.ones(4, dtype=np.float32),
            np.ones(4, dtype=np.bool_),
            horizon_steps=4,
            checkpoint_id=DEFAULT_CHECKPOINT_ID,
            device="cpu",
            decode_block_size=None,
        )
        self.assertEqual(out2.shape, (9, 4))
        self.assertEqual(load_calls, [DEFAULT_CHECKPOINT_ID])
        self.assertFalse(forecast_calls[1][1]["has_missing_values"])
        self.assertNotIn("decode_block_size", forecast_calls[1][1])

        next_output[0] = np.ones((9, 3), dtype=np.float64)
        self.assertEqual(
            backend.predict_quantiles(
                np.ones(4, dtype=np.float32),
                np.ones(4, dtype=np.bool_),
                horizon_steps=3,
                checkpoint_id=DEFAULT_CHECKPOINT_ID,
                device="cpu",
                decode_block_size=None,
            ).shape,
            (9, 3),
        )

        next_output[0] = np.ones((9,), dtype=np.float64)
        with self.assertRaises(RuntimeError):
            backend.predict_quantiles(
                np.ones(4, dtype=np.float32), np.ones(4, dtype=np.bool_),
                horizon_steps=3, checkpoint_id=DEFAULT_CHECKPOINT_ID, device="cpu", decode_block_size=None,
            )

        next_output[0] = np.ones((9, 2), dtype=np.float64)
        with self.assertRaises(RuntimeError):
            backend.predict_quantiles(
                np.ones(4, dtype=np.float32), np.ones(4, dtype=np.bool_),
                horizon_steps=3, checkpoint_id=DEFAULT_CHECKPOINT_ID, device="cpu", decode_block_size=None,
            )

        bad_mods = {"torch": torch_mod, "toto2": SimpleNamespace()}
        with self.assertRaises(ImportError):
            LazyTotoBackend(import_fn=bad_mods.__getitem__).predict_quantiles(
                np.ones(4, dtype=np.float32), np.ones(4, dtype=np.bool_),
                horizon_steps=3, checkpoint_id=DEFAULT_CHECKPOINT_ID, device="cpu", decode_block_size=None,
            )


if __name__ == "__main__":
    unittest.main()
