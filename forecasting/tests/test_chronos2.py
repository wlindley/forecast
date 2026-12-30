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
from scipy import stats
import torch

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import CodecLookup, Forecaster, ForecasterCodec
from forecasting.baselines._chronos2_runtime import (
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    Chronos2InferenceRequest,
    TorchChronos2Backend,
    build_calendar_covariates,
    coerce_quantile_matrix,
    extrapolate_quantile,
)
from forecasting.baselines.chronos2 import (
    CHRONOS2_FORMAT_VERSION,
    CHRONOS2_MODEL_NAME,
    CHRONOS2_MODEL_VERSION,
    DEFAULT_CHRONOS2_MODEL_ID,
    Chronos2Codec,
    Chronos2Config,
    Chronos2Forecaster,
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
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeChronos2Backend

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
    calls: list[tuple[list[dict[str, object]], int, list[float]]]
    inference_mode_entries: int = 0

    def predict_quantiles(
        self,
        inputs: list[dict[str, object]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
    ) -> tuple[list[_TensorWrapper], NDArray[np.float64]]:
        if torch.is_inference_mode_enabled():
            self.inference_mode_entries += 1
        self.calls.append((inputs, prediction_length, list(quantile_levels)))
        arr = np.tile(np.linspace(10.0, 30.0, len(quantile_levels), dtype=np.float64), (1, prediction_length, 1))
        return ([_TensorWrapper(arr) for _ in inputs], np.full((len(inputs), prediction_length), 20.0, dtype=np.float64))


class _CodecLookupAdapter(CodecLookup):
    def __init__(self, codec: ForecasterCodec) -> None:
        self._codec = codec

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        assert (model_name, model_version) == (self._codec.model_name, self._codec.model_version)
        return self._codec


class Chronos2BackendAndRegistryTest(unittest.TestCase):
    def test_registry_discovery_and_parameter_validation(self) -> None:
        reg = default_registry()
        self.assertIn(CHRONOS2_MODEL_NAME, reg.names)
        spec = reg.get_spec(CHRONOS2_MODEL_NAME)
        self.assertEqual(spec.version, CHRONOS2_MODEL_VERSION)
        self.assertEqual(spec.history.lookback_seconds, 512 * INTERVAL_SECONDS)

        self.assertEqual(DEFAULT_CHRONOS2_MODEL_ID, "autogluon/chronos-2-small")
        self.assertEqual(Chronos2Config().model_id, DEFAULT_CHRONOS2_MODEL_ID)
        model = reg.create(CHRONOS2_MODEL_NAME, {"tail_df": 4.0, "max_staleness_seconds": 600})
        self.assertIsInstance(model, Chronos2Forecaster)
        assert isinstance(model, Chronos2Forecaster)
        self.assertEqual(model.config.model_id, DEFAULT_CHRONOS2_MODEL_ID)
        self.assertEqual(model.config.tail_df, 4.0)
        self.assertEqual(model.config.max_staleness_seconds, 600)
        with self.assertRaises(ValueError):
            reg.create(CHRONOS2_MODEL_NAME, {"unknown_param": 1})

    def test_torch_backend_caches_pipeline_invokes_inference_mode_and_validates_output(self) -> None:
        rec = _PipelineRecord(loaded_args=[], calls=[])

        def _load_pipeline(model_id: str, device: str) -> _PipelineRecord:
            rec.loaded_args.append((model_id, device))
            return rec

        backend = TorchChronos2Backend(DEFAULT_CHRONOS2_MODEL_ID, "cpu", load_pipeline=_load_pipeline)
        self.assertEqual(backend.model_id, DEFAULT_CHRONOS2_MODEL_ID)
        self.assertEqual(backend.device, "cpu")
        self.assertEqual(rec.loaded_args, [])

        inf_req = Chronos2InferenceRequest(
            target=np.arange(32, dtype=np.float32),
            past_covariates={"sin_tod": np.zeros(32, dtype=np.float32)},
            future_covariates={"sin_tod": np.ones(12, dtype=np.float32)},
            prediction_length=12,
            quantile_levels=NATIVE_QUANTILES,
        )
        out1 = backend.predict_quantiles(inf_req)
        out2 = backend.predict_quantiles(
            Chronos2InferenceRequest(np.arange(32, dtype=np.float32), {}, {}, 12, NATIVE_QUANTILES)
        )
        self.assertEqual(out1.shape, (12, len(NATIVE_QUANTILES)))
        self.assertEqual(out2.shape, (12, len(NATIVE_QUANTILES)))
        self.assertEqual(rec.loaded_args, [(DEFAULT_CHRONOS2_MODEL_ID, "cpu")])
        self.assertEqual(rec.inference_mode_entries, 2)
        self.assertIn("past_covariates", rec.calls[0][0][0])
        self.assertIn("future_covariates", rec.calls[0][0][0])
        self.assertNotIn("past_covariates", rec.calls[1][0][0])

        self.assertEqual(coerce_quantile_matrix(np.zeros((1, 1, 4, 3)), 4, 3).shape, (4, 3))
        with self.assertRaises(ValueError):
            coerce_quantile_matrix(np.zeros((3, 3)), 4, 3)
        bad_nan = np.zeros((4, 3))
        bad_nan[0, 0] = math.nan
        with self.assertRaises(ValueError):
            coerce_quantile_matrix(bad_nan, 4, 3)

    def test_torch_backend_predict_quantiles_batch_chunks_by_batch_size(self) -> None:
        rec = _PipelineRecord(loaded_args=[], calls=[])
        backend = TorchChronos2Backend(
            DEFAULT_CHRONOS2_MODEL_ID, "cpu", load_pipeline=lambda m, d: rec, batch_size=4
        )
        self.assertEqual(backend.predict_quantiles_batch([]), [])
        self.assertEqual(rec.calls, [])
        reqs = [
            Chronos2InferenceRequest(np.arange(16, dtype=np.float32), {}, {}, 6, NATIVE_QUANTILES)
            for _ in range(10)
        ]
        outs = backend.predict_quantiles_batch(reqs)
        self.assertEqual(len(outs), 10)
        self.assertTrue(all(o.shape == (6, len(NATIVE_QUANTILES)) for o in outs))
        self.assertEqual([len(call[0]) for call in rec.calls], [4, 4, 2])
        with self.assertRaises(ValueError):
            TorchChronos2Backend(DEFAULT_CHRONOS2_MODEL_ID, "cpu", batch_size=0)


class Chronos2PredictAndCovariatesTest(unittest.TestCase):
    def test_dense_grid_truncation_nan_preservation_and_entity_normalization(self) -> None:
        n_steps = MAX_CONTEXT_STEPS + 50
        ctx = _make_context(
            T0,
            n_steps,
            lambda i, _ts: None if i in (n_steps - 10, n_steps - 5) else (-20.0 + 0.5 * (i % 10)) * (2 + (i % 3)),
            entities_fn=lambda i: 2 + (i % 3),
        )
        backend = FakeChronos2Backend(spread=2.0)
        model = Chronos2Forecaster(backend=backend, lookback_seconds=MAX_CONTEXT_STEPS * INTERVAL_SECONDS)
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.50)
        fc = model.predict(ctx, req)
        assert fc is not None
        self.assertEqual(len(backend.requests), 1)
        sent = backend.requests[0]
        self.assertEqual(sent.target.shape, (MAX_CONTEXT_STEPS,))
        self.assertEqual(sent.prediction_length, 12)
        self.assertEqual(sent.quantile_levels, NATIVE_QUANTILES)
        self.assertTrue(np.isnan(sent.target[-10]))
        self.assertTrue(np.isnan(sent.target[-5]))
        self.assertEqual(int(fc.metadata_dict["context_steps"]), MAX_CONTEXT_STEPS)
        self.assertEqual(int(fc.metadata_dict["valid_points"]), MAX_CONTEXT_STEPS - 2)
        last_idx = n_steps - 1
        expected_norm = -20.0 + 0.5 * (last_idx % 10)
        expected_scale = float(2 + (last_idx % 3))
        self.assertAlmostEqual(float(sent.target[-1]), expected_norm, places=5)
        self.assertAlmostEqual(fc.predicted_kw, expected_norm * expected_scale, places=4)

        unnorm_backend = FakeChronos2Backend(spread=2.0)
        unnorm_model = Chronos2Forecaster(backend=unnorm_backend, normalize_by_active_entities=False)
        fc_unnorm = unnorm_model.predict(ctx, req)
        assert fc_unnorm is not None
        self.assertAlmostEqual(float(unnorm_backend.requests[0].target[-1]), expected_norm * expected_scale, places=4)

    def test_calendar_covariates_across_dst_and_trailing_gap_alignment(self) -> None:
        tz_name = "Pacific/Auckland"
        tz = ZoneInfo(tz_name)
        dst_spring_start = int(datetime(2025, 9, 27, 12, 0, tzinfo=tz).timestamp())
        ctx = _make_context(dst_spring_start, 288, lambda i, _ts: 50.0 + float(i % 12), tz_name=tz_name)
        origin_utc = ctx.as_of_utc + 600
        backend = FakeChronos2Backend(spread=1.0)
        model = Chronos2Forecaster(backend=backend, max_staleness_seconds=900)
        req = ForecastRequest(origin_utc=origin_utc, horizon_seconds=1800, target_quantile=0.50)
        fc = model.predict(ctx, req)
        assert fc is not None
        sent = backend.requests[0]
        self.assertEqual(sent.target.shape, (290,))
        self.assertTrue(np.isnan(sent.target[-1]))
        self.assertTrue(np.isnan(sent.target[-2]))
        self.assertEqual(sent.prediction_length, 6)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")
        expected_keys = {"sin_tod", "cos_tod", "sin_dow", "cos_dow", "is_weekend"}
        self.assertEqual(set(sent.past_covariates), expected_keys)
        self.assertEqual(set(sent.future_covariates), expected_keys)
        for key in expected_keys:
            self.assertEqual(sent.past_covariates[key].shape, (290,))
            self.assertEqual(sent.future_covariates[key].shape, (6,))

        future_last_ts = origin_utc + 1800
        dt_last = datetime.fromtimestamp(future_last_ts, tz)
        tod_frac = (dt_last.hour * 3600 + dt_last.minute * 60 + dt_last.second) / 86400.0
        dow_frac = (dt_last.weekday() + tod_frac) / 7.0
        self.assertAlmostEqual(float(sent.future_covariates["sin_tod"][-1]), math.sin(2.0 * math.pi * tod_frac), places=5)
        self.assertAlmostEqual(float(sent.future_covariates["cos_tod"][-1]), math.cos(2.0 * math.pi * tod_frac), places=5)
        self.assertAlmostEqual(float(sent.future_covariates["sin_dow"][-1]), math.sin(2.0 * math.pi * dow_frac), places=5)
        self.assertAlmostEqual(float(sent.future_covariates["is_weekend"][-1]), 1.0 if dt_last.weekday() >= 5 else 0.0)

        empty_covs = build_calendar_covariates(np.empty(0, dtype=np.int64), tz)
        self.assertTrue(all(arr.size == 0 for arr in empty_covs.values()))

        no_cov_backend = FakeChronos2Backend(spread=1.0)
        no_cov_model = Chronos2Forecaster(backend=no_cov_backend, use_calendar_covariates=False)
        self.assertIsNotNone(no_cov_model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=900)))
        self.assertEqual(no_cov_backend.requests[0].past_covariates, {})
        self.assertEqual(no_cov_backend.requests[0].future_covariates, {})


class Chronos2QuantileAndTailTest(unittest.TestCase):
    def test_native_interpolated_upper_and_lower_student_t_extrapolation(self) -> None:
        df = 4.5
        mu, sigma = -15.0, 8.0
        native_vals = np.asarray([mu + sigma * float(stats.t.ppf(q, df)) for q in NATIVE_QUANTILES], dtype=np.float64)

        val_50, mode_50 = extrapolate_quantile(native_vals, 0.50, df)
        self.assertEqual(mode_50, "native")
        self.assertAlmostEqual(val_50, mu, places=6)

        val_mid, mode_mid = extrapolate_quantile(native_vals, 0.97, df)
        self.assertEqual(mode_mid, "interpolated")
        expected_mid = 0.5 * (native_vals[19] + native_vals[20])
        self.assertAlmostEqual(val_mid, expected_mid, places=6)

        val_999, mode_999 = extrapolate_quantile(native_vals, 0.999, df)
        self.assertEqual(mode_999, "student_t_upper")
        self.assertAlmostEqual(val_999, mu + sigma * float(stats.t.ppf(0.999, df)), places=6)

        val_995, _ = extrapolate_quantile(native_vals, 0.995, df)
        val_9995, _ = extrapolate_quantile(native_vals, 0.9995, df)
        self.assertLess(native_vals[-1], val_995)
        self.assertLess(val_995, val_999)
        self.assertLess(val_999, val_9995)

        val_001, mode_001 = extrapolate_quantile(native_vals, 0.001, df)
        self.assertEqual(mode_001, "student_t_lower")
        self.assertAlmostEqual(val_001, mu + sigma * float(stats.t.ppf(0.001, df)), places=6)

        val_99, mode_99 = extrapolate_quantile(native_vals, 0.99, df)
        self.assertEqual(mode_99, "native")
        self.assertAlmostEqual(val_99, float(native_vals[-1]), places=9)
        self.assertEqual(Chronos2Config().tail_df, 15.0)

        spiky = native_vals.copy()
        spiky[-1] = spiky[-2] + 40.0
        spiky_999, _ = extrapolate_quantile(spiky, 0.999, df)
        t99, t999 = (float(stats.t.ppf(q, df)) for q in (0.99, 0.999))
        expected_spiky = spiky[-1] + ((spiky[-1] - spiky[10]) / t99) * (t999 - t99)
        self.assertAlmostEqual(spiky_999, expected_spiky, places=6)

        zeros = np.zeros(len(NATIVE_QUANTILES), dtype=np.float64)
        self.assertEqual(extrapolate_quantile(zeros, 0.999, df)[0], 0.0)

        crossed = native_vals.copy()
        crossed[-1] = crossed[-2] - 5.0
        crossed_99, _ = extrapolate_quantile(crossed, 0.99, df)
        self.assertAlmostEqual(crossed_99, crossed[-2], places=6)

        with self.assertRaises(ValueError):
            extrapolate_quantile(np.zeros(5, dtype=np.float64), 0.999, df)
        nan_vals = native_vals.copy()
        nan_vals[0] = math.nan
        with self.assertRaises(ValueError):
            extrapolate_quantile(nan_vals, 0.999, df)

    def test_end_to_end_upper_tail_metadata_and_zero_lookahead(self) -> None:
        ctx = _make_context(T0, 48, lambda i, _ts: 100.0 + float(i % 5))
        backend = FakeChronos2Backend(spread=5.0, tail_df=4.5)
        model = Chronos2Forecaster(backend=backend, tail_df=4.5)
        fc = model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999))
        assert fc is not None
        self.assertEqual(fc.metadata_dict["tail_mode"], "student_t_upper")
        self.assertGreater(fc.predicted_kw, float(fc.metadata_dict["q99_kw"]))
        self.assertGreater(float(fc.metadata_dict["q99_kw"]), float(fc.metadata_dict["q95_kw"]))
        self.assertGreater(float(fc.metadata_dict["q95_kw"]), float(fc.metadata_dict["q50_kw"]))

        future_ctx = _make_context(T0, 48, lambda i, _ts: 100.0, as_of_utc=T0 + 47 * INTERVAL_SECONDS)
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=T0 + 46 * INTERVAL_SECONDS))


class Chronos2AbstentionConfigAndCodecTest(unittest.TestCase):
    def test_abstains_on_empty_stale_or_insufficient_valid_points(self) -> None:
        backend = FakeChronos2Backend()
        model = Chronos2Forecaster(backend=backend, max_staleness_seconds=600, min_valid_points=10)

        empty = _make_context(T0, 0, lambda _i, _ts: None, as_of_utc=T0)
        self.assertIsNone(model.predict(empty, ForecastRequest(origin_utc=T0)))

        all_missing = _make_context(T0, 20, lambda _i, _ts: None)
        self.assertIsNone(model.predict(all_missing, ForecastRequest(origin_utc=all_missing.as_of_utc)))

        stale_ctx = _make_context(T0, 20, lambda i, _ts: 10.0 if i < 15 else None)
        self.assertIsNone(model.predict(stale_ctx, ForecastRequest(origin_utc=stale_ctx.as_of_utc)))

        too_few = _make_context(T0, 20, lambda i, _ts: 10.0 if i >= 12 else None)
        self.assertIsNone(model.predict(too_few, ForecastRequest(origin_utc=too_few.as_of_utc)))
        self.assertEqual(backend.requests, [])

    def test_config_validation_and_constructor_guards(self) -> None:
        bad_kwargs: list[dict[str, object]] = [
            {"model_id": ""},
            {"model_id": f"  {DEFAULT_CHRONOS2_MODEL_ID}  "},
            {"device": ""},
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"lookback_seconds": (MAX_CONTEXT_STEPS + 1) * INTERVAL_SECONDS},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 7200, "lookback_seconds": 3600},
            {"min_valid_points": 0},
            {"min_valid_points": 13, "lookback_seconds": 3600},
            {"normalize_by_active_entities": 1},
            {"use_calendar_covariates": "yes"},
            {"tail_df": 1.0},
            {"tail_df": math.nan},
            {"tail_df": True},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Chronos2Config(**kwargs)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            Chronos2Forecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Chronos2Forecaster(backend="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Chronos2Config.from_dict({"model_id": DEFAULT_CHRONOS2_MODEL_ID})

    def test_codec_utf8_json_roundtrip_and_rejection_guards(self) -> None:
        cfg = Chronos2Config(
            model_id=DEFAULT_CHRONOS2_MODEL_ID,
            lookback_seconds=7 * 86400,
            max_staleness_seconds=1800,
            min_valid_points=12,
            normalize_by_active_entities=False,
            use_calendar_covariates=False,
            tail_df=5.0,
            device="cpu",
        )
        model = Chronos2Forecaster(config=cfg)
        codec = Chronos2Codec()
        self.assertIsInstance(codec, ForecasterCodec)

        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], CHRONOS2_FORMAT_VERSION)
        self.assertEqual(parsed["config"], cfg.to_dict())

        store = InMemoryForecasterStore(_CodecLookupAdapter(codec))
        manifest = store.save(model, ArtifactProvenance("chronos2-1", (REF,), T0, 3600, 0.999, T0))
        loaded = store.load("chronos2-1").forecaster
        self.assertIsInstance(loaded, Chronos2Forecaster)
        assert isinstance(loaded, Chronos2Forecaster)
        self.assertEqual(loaded.config, cfg)
        self.assertEqual(loaded.spec, model.spec)

        with self.assertRaises(TypeError):
            codec.serialize(default_registry().create("persistence"))

        bad_manifest = ArtifactManifest(
            "chronos2-bad", CHRONOS2_MODEL_NAME, CHRONOS2_MODEL_VERSION, "99",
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
