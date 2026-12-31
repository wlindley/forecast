from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import json
import math
import unittest
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
import torch

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import CodecLookup, ForecasterCodec
from forecasting.baselines._chronos3_runtime import (
    DEFAULT_CHRONOS3_MODEL_ID,
    IDX_Q50,
    IDX_Q99,
    IDX_Q999,
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    Chronos3InferenceRequest,
    TorchChronos3Backend,
    resolve_native_quantile,
)
from forecasting.baselines.chronos3 import (
    CHRONOS3_FORMAT_VERSION,
    CHRONOS3_MODEL_NAME,
    CHRONOS3_MODEL_VERSION,
    DEFAULT_CONTEXT_STEPS,
    MAX_NATIVE_HORIZON_SECONDS,
    Chronos3Codec,
    Chronos3Config,
    Chronos3Forecaster,
)
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ComputeTier,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeChronos3Backend

T0 = 1_764_547_200
REF = SeriesRef("heatpump", "fleet_total")


def _make_context(
    start_utc: int,
    n_steps: int,
    value_fn: Callable[[int, int], float | None],
    *,
    tz_name: str = "UTC",
    entities_fn: Callable[[int], int] | None = None,
    ref: SeriesRef = REF,
    as_of_utc: int | None = None,
) -> ForecastContext:
    pts: list[HistoryPoint] = []
    for i in range(n_steps):
        ts = start_utc + i * INTERVAL_SECONDS
        val = value_fn(i, ts)
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = entities_fn(i) if entities_fn is not None else 10
            pts.append(HistoryPoint(ts, float(val), ent))
    end_ts = start_utc + (n_steps - 1) * INTERVAL_SECONDS if n_steps > 0 else start_utc
    effective_as_of = end_ts if as_of_utc is None else as_of_utc
    hist_start = start_utc if n_steps > 0 else effective_as_of + INTERVAL_SECONDS
    return ForecastContext(ref, effective_as_of, tz_name, SeriesHistory(ref, hist_start, effective_as_of, tuple(pts)))


@dataclass
class _TensorWrapper:
    data: NDArray[np.float64]

    def detach(self) -> _TensorWrapper:
        return self

    def cpu(self) -> _TensorWrapper:
        return self

    def numpy(self) -> NDArray[np.float64]:
        return self.data


@dataclass
class _PipelineRecord:
    loaded_args: list[tuple[str, str]]
    calls: list[tuple[list[dict[str, object]], int, list[float], dict[str, object]]]
    text_encoder: object = "should_be_disabled"
    inference_mode_entries: int = 0

    def predict_quantiles(
        self,
        inputs: list[dict[str, object]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
        **kwargs: object,
    ) -> tuple[list[_TensorWrapper], list[NDArray[np.float64]]]:
        if torch.is_inference_mode_enabled():
            self.inference_mode_entries += 1
        self.calls.append((inputs, prediction_length, list(quantile_levels), dict(kwargs)))
        arr = np.tile(np.linspace(-10.0, 30.0, len(quantile_levels), dtype=np.float64), (1, prediction_length, 1))
        return ([_TensorWrapper(arr)], [np.full((1, prediction_length), 10.0, dtype=np.float64)])


class _CodecLookupAdapter(CodecLookup):
    def __init__(self, codec: ForecasterCodec) -> None:
        self._codec = codec

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        assert (model_name, model_version) == (self._codec.model_name, self._codec.model_version)
        return self._codec


class Chronos3BackendAndRegistryTest(unittest.TestCase):
    def test_registry_discovery_and_parameter_validation(self) -> None:
        reg = default_registry()
        self.assertIn(CHRONOS3_MODEL_NAME, reg.names)
        spec = reg.get_spec(CHRONOS3_MODEL_NAME)
        self.assertEqual(spec.version, CHRONOS3_MODEL_VERSION)
        self.assertEqual(spec.compute_tier, ComputeTier.HEAVY)
        self.assertEqual(DEFAULT_CONTEXT_STEPS, 2016)
        self.assertEqual(spec.history.lookback_seconds, 2016 * INTERVAL_SECONDS)
        self.assertEqual(DEFAULT_CHRONOS3_MODEL_ID, "amazon/chronos-3-tiny")
        self.assertFalse(Chronos3Config().symmetric_averaging)

        model = reg.create(CHRONOS3_MODEL_NAME, {"symmetric_averaging": True, "max_staleness_seconds": 600})
        self.assertIsInstance(model, Chronos3Forecaster)
        assert isinstance(model, Chronos3Forecaster)
        self.assertEqual(model.config.model_id, DEFAULT_CHRONOS3_MODEL_ID)
        self.assertTrue(model.config.symmetric_averaging)
        self.assertEqual(model.config.max_staleness_seconds, 600)
        with self.assertRaises(ValueError):
            reg.create(CHRONOS3_MODEL_NAME, {"unknown_param": 1})

    def test_torch_backend_disables_text_encoder_sets_cpu_flags_and_caches(self) -> None:
        rec = _PipelineRecord(loaded_args=[], calls=[])

        def _load_pipeline(model_id: str, device: str) -> _PipelineRecord:
            rec.loaded_args.append((model_id, device))
            return rec

        backend = TorchChronos3Backend(DEFAULT_CHRONOS3_MODEL_ID, "cpu", load_pipeline=_load_pipeline)
        self.assertEqual(backend.model_id, DEFAULT_CHRONOS3_MODEL_ID)
        self.assertEqual(backend.device, "cpu")
        self.assertFalse(backend.symmetric_averaging)
        self.assertEqual(rec.loaded_args, [])

        inf_req = Chronos3InferenceRequest(
            target=np.arange(32, dtype=np.float32),
            past_covariates={"sin_tod": np.zeros(32, dtype=np.float32)},
            future_covariates={"sin_tod": np.ones(12, dtype=np.float32)},
            prediction_length=12,
            quantile_levels=NATIVE_QUANTILES,
        )
        out1 = backend.predict_quantiles(inf_req)
        out2 = backend.predict_quantiles(
            Chronos3InferenceRequest(np.arange(32, dtype=np.float32), {}, {}, 12, NATIVE_QUANTILES)
        )
        self.assertIsNone(rec.text_encoder)
        self.assertEqual(out1.shape, (12, len(NATIVE_QUANTILES)))
        self.assertEqual(out2.shape, (12, len(NATIVE_QUANTILES)))
        self.assertEqual(rec.loaded_args, [(DEFAULT_CHRONOS3_MODEL_ID, "cpu")])
        self.assertEqual(rec.inference_mode_entries, 2)
        self.assertIn("past_covariates", rec.calls[0][0][0])
        self.assertNotIn("past_covariates", rec.calls[1][0][0])
        passed_kwargs = rec.calls[0][3]
        self.assertEqual(
            passed_kwargs,
            {
                "cross_learning": False,
                "limit_prediction_length": True,
                "symmetric_averaging": False,
                "trend_differencing": False,
                "context_upsampling": False,
                "clip_nonnegative": False,
                "snap_integers": False,
            },
        )
        self.assertNotIn("text", passed_kwargs)

        sym_rec = _PipelineRecord(loaded_args=[], calls=[])
        sym_backend = TorchChronos3Backend(
            DEFAULT_CHRONOS3_MODEL_ID, "cpu", symmetric_averaging=True, load_pipeline=lambda _m, _d: sym_rec
        )
        self.assertTrue(sym_backend.symmetric_averaging)
        sym_backend.predict_quantiles(inf_req)
        self.assertTrue(sym_rec.calls[0][3]["symmetric_averaging"])
        with self.assertRaises(ValueError):
            TorchChronos3Backend(DEFAULT_CHRONOS3_MODEL_ID, symmetric_averaging="no")  # type: ignore[arg-type]


class Chronos3QuantilesAndPredictTest(unittest.TestCase):
    def test_native_103_quantiles_interpolation_clamping_and_monotonicity(self) -> None:
        self.assertEqual(len(NATIVE_QUANTILES), 103)
        self.assertEqual(NATIVE_QUANTILES[0], 0.001)
        self.assertEqual(NATIVE_QUANTILES[IDX_Q50], 0.50)
        self.assertEqual(NATIVE_QUANTILES[IDX_Q99], 0.99)
        self.assertEqual(NATIVE_QUANTILES[IDX_Q999], 0.999)

        native_vals = np.linspace(-50.0, 50.0, len(NATIVE_QUANTILES), dtype=np.float64)
        val_999, mode_999 = resolve_native_quantile(native_vals, 0.999)
        self.assertEqual(mode_999, "native")
        self.assertAlmostEqual(val_999, float(native_vals[IDX_Q999]), places=9)

        val_50, mode_50 = resolve_native_quantile(native_vals, 0.50)
        self.assertEqual(mode_50, "native")
        self.assertAlmostEqual(val_50, float(native_vals[IDX_Q50]), places=9)

        val_mid, mode_mid = resolve_native_quantile(native_vals, 0.997)
        self.assertEqual(mode_mid, "interpolated")
        expected_mid = 0.5 * (native_vals[101] + native_vals[102])
        self.assertAlmostEqual(val_mid, expected_mid, places=9)

        val_hi, mode_hi = resolve_native_quantile(native_vals, 0.9995)
        self.assertEqual(mode_hi, "clamped_upper")
        self.assertAlmostEqual(val_hi, float(native_vals[-1]), places=9)

        val_lo, mode_lo = resolve_native_quantile(native_vals, 0.0005)
        self.assertEqual(mode_lo, "clamped_lower")
        self.assertAlmostEqual(val_lo, float(native_vals[0]), places=9)

        crossed = native_vals.copy()
        crossed[-1] = crossed[-2] - 5.0
        crossed_999, mode_crossed = resolve_native_quantile(crossed, 0.999)
        self.assertEqual(mode_crossed, "native")
        self.assertAlmostEqual(crossed_999, float(crossed[-2]), places=9)

        with self.assertRaises(ValueError):
            resolve_native_quantile(np.zeros(21, dtype=np.float64), 0.999)
        nan_vals = native_vals.copy()
        nan_vals[0] = math.nan
        with self.assertRaises(ValueError):
            resolve_native_quantile(nan_vals, 0.999)

    def test_7day_context_signed_loads_and_native_q999_output(self) -> None:
        n_steps = DEFAULT_CONTEXT_STEPS + 40
        ctx = _make_context(
            T0,
            n_steps,
            lambda i, _ts: None if i == n_steps - 5 else (-120.0 + 0.5 * (i % 10)) * (2 + (i % 3)),
            entities_fn=lambda i: 2 + (i % 3),
        )
        backend = FakeChronos3Backend(spread=1.0, tail_df=10.0)
        model = Chronos3Forecaster(backend=backend)
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        fc = model.predict(ctx, req)
        assert fc is not None
        sent = backend.requests[0]
        self.assertEqual(sent.target.shape, (DEFAULT_CONTEXT_STEPS,))
        self.assertEqual(sent.prediction_length, 12)
        self.assertEqual(sent.quantile_levels, NATIVE_QUANTILES)
        self.assertTrue(np.isnan(sent.target[-5]))
        self.assertEqual(fc.metadata_dict["tail_mode"], "native")
        self.assertEqual(int(fc.metadata_dict["context_steps"]), DEFAULT_CONTEXT_STEPS)
        self.assertEqual(int(fc.metadata_dict["valid_points"]), DEFAULT_CONTEXT_STEPS - 1)
        self.assertLess(fc.predicted_kw, 0.0)
        self.assertAlmostEqual(fc.predicted_kw, float(fc.metadata_dict["q999_kw"]), places=5)
        self.assertGreater(float(fc.metadata_dict["q999_kw"]), float(fc.metadata_dict["q99_kw"]))
        self.assertGreater(float(fc.metadata_dict["q99_kw"]), float(fc.metadata_dict["q50_kw"]))

    def test_calendar_covariates_dst_and_zero_lookahead(self) -> None:
        tz_name = "Pacific/Auckland"
        tz = ZoneInfo(tz_name)
        dst_start = int(datetime(2025, 9, 27, 12, 0, tzinfo=tz).timestamp())
        ctx = _make_context(dst_start, 288, lambda i, _ts: 50.0 + float(i % 12), tz_name=tz_name)
        backend = FakeChronos3Backend(spread=2.0)
        model = Chronos3Forecaster(backend=backend)
        fc = model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        expected_keys = {"sin_tod", "cos_tod", "sin_dow", "cos_dow", "is_weekend"}
        self.assertEqual(set(backend.requests[0].past_covariates), expected_keys)
        self.assertEqual(set(backend.requests[0].future_covariates), expected_keys)

        no_cov_backend = FakeChronos3Backend(spread=2.0)
        no_cov_model = Chronos3Forecaster(backend=no_cov_backend, use_calendar_covariates=False)
        self.assertIsNotNone(no_cov_model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=900)))
        self.assertEqual(no_cov_backend.requests[0].past_covariates, {})
        self.assertEqual(no_cov_backend.requests[0].future_covariates, {})

        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc - INTERVAL_SECONDS))


class Chronos3CanPredictAbstentionAndCodecTest(unittest.TestCase):
    def test_can_predict_and_abstention_guards(self) -> None:
        backend = FakeChronos3Backend()
        model = Chronos3Forecaster(backend=backend, max_staleness_seconds=600, min_valid_points=10)
        self.assertEqual(model.can_predict(3600), (True, None))
        self.assertEqual(model.can_predict(MAX_NATIVE_HORIZON_SECONDS), (True, None))
        self.assertFalse(model.can_predict(MAX_NATIVE_HORIZON_SECONDS + INTERVAL_SECONDS)[0])
        self.assertFalse(model.can_predict(3600, available_history_seconds=9 * INTERVAL_SECONDS)[0])

        empty = _make_context(T0, 0, lambda _i, _ts: None, as_of_utc=T0)
        self.assertIsNone(model.predict(empty, ForecastRequest(origin_utc=T0)))
        stale = _make_context(T0, 20, lambda i, _ts: 10.0 if i < 15 else None)
        self.assertIsNone(model.predict(stale, ForecastRequest(origin_utc=stale.as_of_utc)))
        too_few = _make_context(T0, 20, lambda i, _ts: 10.0 if i >= 12 else None)
        self.assertIsNone(model.predict(too_few, ForecastRequest(origin_utc=too_few.as_of_utc)))
        self.assertEqual(backend.requests, [])

    def test_config_validation_and_codec_roundtrip(self) -> None:
        bad_kwargs: list[dict[str, object]] = [
            {"model_id": ""},
            {"device": ""},
            {"lookback_seconds": 0},
            {"lookback_seconds": (MAX_CONTEXT_STEPS + 1) * INTERVAL_SECONDS},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 7200, "lookback_seconds": 3600},
            {"min_valid_points": 0},
            {"normalize_by_active_entities": 1},
            {"use_calendar_covariates": "yes"},
            {"symmetric_averaging": 1},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Chronos3Config(**kwargs)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            Chronos3Forecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Chronos3Forecaster(backend="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Chronos3Config.from_dict({"model_id": DEFAULT_CHRONOS3_MODEL_ID})

        cfg = Chronos3Config(
            model_id=DEFAULT_CHRONOS3_MODEL_ID,
            lookback_seconds=14 * 86400,
            max_staleness_seconds=1800,
            min_valid_points=12,
            normalize_by_active_entities=False,
            use_calendar_covariates=False,
            symmetric_averaging=True,
            device="cpu",
        )
        model = Chronos3Forecaster(config=cfg)
        codec = Chronos3Codec()
        self.assertIsInstance(codec, ForecasterCodec)

        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], CHRONOS3_FORMAT_VERSION)
        self.assertEqual(parsed["config"], cfg.to_dict())

        store = InMemoryForecasterStore(_CodecLookupAdapter(codec))
        manifest = store.save(model, ArtifactProvenance("chronos3-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("chronos3-1").forecaster
        self.assertIsInstance(loaded, Chronos3Forecaster)
        assert isinstance(loaded, Chronos3Forecaster)
        self.assertEqual(loaded.config, cfg)
        self.assertEqual(loaded.spec, model.spec)

        with self.assertRaises(TypeError):
            codec.serialize(default_registry().create("persistence"))
        bad_manifest = ArtifactManifest(
            "chronos3-bad", CHRONOS3_MODEL_NAME, CHRONOS3_MODEL_VERSION, "99",
            (REF,), T0, 3600, 0.999, HistorySpec(3600), T0, "a" * 64, 2,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        with self.assertRaises(ValueError):
            codec.deserialize(b'{"format_version": "2", "config": {}}', manifest)
        with self.assertRaises(ValueError):
            codec.deserialize(b'{"format_version": "1", "config": "bad"}', manifest)


if __name__ == "__main__":
    unittest.main()
