from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
from types import SimpleNamespace
import unittest
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.baselines.chronos3 import (
    CHRONOS3_FORMAT_VERSION,
    CHRONOS3_MODEL_VERSION,
    CHRONOS3_NATIVE_QUANTILES,
    CHRONOS3_TINY_MODEL_NAME,
    DEFAULT_DEVICE,
    DEFAULT_LOOKBACK_SECONDS,
    DEFAULT_MAX_STALENESS_SECONDS,
    DEFAULT_MIN_VALID_POINTS,
    DEFAULT_MODEL_ID,
    MAX_CONTEXT_STEPS,
    MAX_LOOKBACK_SECONDS,
    Chronos3Codec,
    Chronos3Config,
    Chronos3Forecaster,
    TorchChronos3Backend,
    normalize_quantile_output,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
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
from forecasting.tests.fakes import FakeChronos3Backend

T0 = 1_764_547_200
NZ_SERIES = SeriesRef("nz_emi", "total", "NZ")
HP_SERIES = SeriesRef("heatpump", "fleet_total")


def _make_context(
    n_steps: int,
    *,
    start_utc: int = T0,
    series: SeriesRef = NZ_SERIES,
    tz: str = "Pacific/Auckland",
    missing_indices: frozenset[int] = frozenset(),
    entities_fn: object = None,
    load_fn: object = None,
    as_of_utc: int | None = None,
) -> ForecastContext:
    points: list[HistoryPoint] = []
    for idx in range(n_steps):
        ts = start_utc + idx * INTERVAL_SECONDS
        if idx in missing_indices:
            points.append(HistoryPoint(ts, None, 0))
            continue
        ent = int(entities_fn(idx)) if callable(entities_fn) else 10
        load = float(load_fn(idx)) if callable(load_fn) else 100.0 + 0.5 * idx
        points.append(HistoryPoint(ts, load, ent))
    end_ts = start_utc + (n_steps - 1) * INTERVAL_SECONDS if n_steps > 0 else start_utc
    effective_as_of = end_ts if as_of_utc is None else as_of_utc
    hist = SeriesHistory(series, start_utc, effective_as_of, tuple(points))
    return ForecastContext(series, effective_as_of, tz, hist)


class Chronos3ConfigAndQuantilesTest(unittest.TestCase):
    def test_defaults_native_quantile_grid_and_config_roundtrip(self) -> None:
        cfg = Chronos3Config()
        self.assertEqual(cfg.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(cfg.device, DEFAULT_DEVICE)
        self.assertEqual(cfg.lookback_seconds, DEFAULT_LOOKBACK_SECONDS)
        self.assertEqual(cfg.max_staleness_seconds, DEFAULT_MAX_STALENESS_SECONDS)
        self.assertEqual(cfg.min_valid_points, DEFAULT_MIN_VALID_POINTS)
        self.assertTrue(cfg.normalize_by_active_entities)
        self.assertTrue(cfg.use_calendar_covariates)
        self.assertEqual(cfg.max_context_steps, 8_064)

        max_cfg = Chronos3Config(lookback_seconds=MAX_LOOKBACK_SECONDS)
        self.assertEqual(max_cfg.max_context_steps, MAX_CONTEXT_STEPS)
        self.assertEqual(Chronos3Config.from_dict(cfg.to_dict()), cfg)

        self.assertEqual(len(CHRONOS3_NATIVE_QUANTILES), 103)
        self.assertEqual(CHRONOS3_NATIVE_QUANTILES[0], 0.001)
        self.assertEqual(CHRONOS3_NATIVE_QUANTILES[1], 0.005)
        self.assertEqual(CHRONOS3_NATIVE_QUANTILES[-2], 0.995)
        self.assertEqual(CHRONOS3_NATIVE_QUANTILES[-1], 0.999)
        self.assertEqual(CHRONOS3_NATIVE_QUANTILES, tuple(sorted(set(CHRONOS3_NATIVE_QUANTILES))))

    def test_config_and_constructor_validation_errors(self) -> None:
        bad_kwargs: list[dict[str, object]] = [
            {"model_id": ""},
            {"device": "   "},
            {"lookback_seconds": 0},
            {"lookback_seconds": 301},
            {"lookback_seconds": MAX_LOOKBACK_SECONDS + INTERVAL_SECONDS},
            {"lookback_seconds": 3600, "max_staleness_seconds": 3900},
            {"min_valid_points": 0},
            {"lookback_seconds": 3600, "min_valid_points": 13},
            {"normalize_by_active_entities": 1},
            {"use_calendar_covariates": "yes"},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Chronos3Config(**kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            Chronos3Config.from_dict("not-a-mapping")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Chronos3Config.from_dict({"model_id": DEFAULT_MODEL_ID})
        with self.assertRaises(ValueError):
            Chronos3Forecaster(unknown_param=1)
        with self.assertRaises(TypeError):
            Chronos3Forecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Chronos3Forecaster(backend=object())  # type: ignore[arg-type]


class Chronos3ForecasterPredictionTest(unittest.TestCase):
    def test_dense_grid_nan_preservation_entity_normalization_and_signed_load(self) -> None:
        backend = FakeChronos3Backend()
        cfg = Chronos3Config(lookback_seconds=30 * INTERVAL_SECONDS, min_valid_points=10)
        model = Chronos3Forecaster(cfg, backend=backend)
        ctx = _make_context(
            40,
            missing_indices=frozenset({15, 25}),
            entities_fn=lambda i: 4 if i < 35 else 8,
            load_fn=lambda i: (-40.0 if i % 2 == 0 else 80.0) * (1.0 if i < 35 else 2.0),
        )
        origin = ctx.as_of_utc
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fc = model.predict(ctx, req)
        self.assertIsNotNone(fc)
        assert fc is not None
        self.assertEqual(len(backend.calls), 1)
        call = backend.calls[0]
        self.assertEqual(call.target.size, 30)
        self.assertEqual(call.prediction_length, 12)
        self.assertEqual(call.quantile_levels, (0.999,))
        self.assertTrue(np.isnan(call.target[5]))
        self.assertTrue(np.isnan(call.target[15]))
        self.assertAlmostEqual(float(call.target[0]), -10.0)
        self.assertAlmostEqual(float(call.target[-1]), 20.0)
        expected_raw = 20.0 + 0.5 * 12 + 10.0 * 0.999
        self.assertAlmostEqual(fc.predicted_kw, expected_raw * 8.0, places=9)
        self.assertEqual(fc.metadata_dict["quantile_mode"], "native")
        self.assertEqual(fc.metadata_dict["context_steps"], "30")
        self.assertEqual(fc.metadata_dict["valid_points"], "28")
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "0")

        raw_backend = FakeChronos3Backend()
        raw_model = Chronos3Forecaster(
            Chronos3Config(lookback_seconds=30 * INTERVAL_SECONDS, min_valid_points=10, normalize_by_active_entities=False),
            backend=raw_backend,
        )
        fc_raw = raw_model.predict(ctx, req)
        assert fc_raw is not None
        self.assertAlmostEqual(float(raw_backend.calls[0].target[-1]), 160.0)
        self.assertAlmostEqual(fc_raw.predicted_kw, 160.0 + 0.5 * 12 + 10.0 * 0.999, places=9)

    def test_calendar_covariates_dst_safety_and_disable_toggle(self) -> None:
        tz_name = "Europe/London"
        tz = ZoneInfo(tz_name)
        dst_day_start = int(datetime(2025, 3, 29, 22, 0, tzinfo=timezone.utc).timestamp())
        ctx = _make_context(72, start_utc=dst_day_start, series=HP_SERIES, tz=tz_name)
        backend = FakeChronos3Backend()
        model = Chronos3Forecaster(Chronos3Config(min_valid_points=10), backend=backend)
        req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
        fc = model.predict(ctx, req)
        self.assertIsNotNone(fc)
        call = backend.calls[0]
        expected_keys = {"tod_sin", "tod_cos", "dow_sin", "dow_cos", "is_weekend"}
        self.assertEqual(set(call.past_covariates), expected_keys)
        self.assertEqual(set(call.future_covariates), expected_keys)
        for key in expected_keys:
            self.assertEqual(call.past_covariates[key].shape, (72,))
            self.assertEqual(call.future_covariates[key].shape, (12,))
        first_future_dt = datetime.fromtimestamp(req.origin_utc + INTERVAL_SECONDS, tz)
        expected_tod = (first_future_dt.hour * 3600 + first_future_dt.minute * 60) / 86_400.0
        self.assertAlmostEqual(float(call.future_covariates["tod_sin"][0]), math.sin(2.0 * math.pi * expected_tod), places=9)
        self.assertAlmostEqual(float(call.future_covariates["tod_cos"][0]), math.cos(2.0 * math.pi * expected_tod), places=9)
        self.assertEqual(float(call.future_covariates["is_weekend"][0]), 1.0 if first_future_dt.weekday() >= 5 else 0.0)

        no_cov_backend = FakeChronos3Backend()
        no_cov_model = Chronos3Forecaster(
            Chronos3Config(min_valid_points=10, use_calendar_covariates=False), backend=no_cov_backend
        )
        self.assertIsNotNone(no_cov_model.predict(ctx, req))
        self.assertEqual(no_cov_backend.calls[0].past_covariates, {})
        self.assertEqual(no_cov_backend.calls[0].future_covariates, {})

    def test_quantile_interpolation_clamping_and_horizon_indexing(self) -> None:
        def handler(
            _t: NDArray[np.float64],
            _pc: Mapping[str, NDArray[np.float64]],
            _fc: Mapping[str, NDArray[np.float64]],
            pred_len: int,
            levels: tuple[float, ...],
        ) -> NDArray[np.float64]:
            steps = np.arange(1, pred_len + 1, dtype=np.float64)[:, None]
            qs = np.array(levels, dtype=np.float64)[None, :]
            return 100.0 * steps + 1000.0 * qs

        backend = FakeChronos3Backend(handler=handler)
        model = Chronos3Forecaster(
            Chronos3Config(min_valid_points=10, normalize_by_active_entities=False), backend=backend
        )
        ctx = _make_context(30)

        fc_interp = model.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon_seconds=1800, target_quantile=0.997))
        assert fc_interp is not None
        self.assertEqual(backend.calls[-1].quantile_levels, (0.995, 0.999))
        self.assertEqual(fc_interp.metadata_dict["quantile_mode"], "interpolated")
        self.assertAlmostEqual(fc_interp.predicted_kw, 100.0 * 6 + 1000.0 * 0.997, places=9)

        fc_low = model.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon_seconds=300, target_quantile=0.0005))
        assert fc_low is not None
        self.assertEqual(backend.calls[-1].quantile_levels, (0.001,))
        self.assertEqual(fc_low.metadata_dict["quantile_mode"], "clamped")
        self.assertAlmostEqual(fc_low.predicted_kw, 100.0 + 1000.0 * 0.001, places=9)

        fc_high = model.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon_seconds=300, target_quantile=0.9995))
        assert fc_high is not None
        self.assertEqual(backend.calls[-1].quantile_levels, (0.999,))
        self.assertEqual(fc_high.metadata_dict["quantile_mode"], "clamped")
        self.assertAlmostEqual(fc_high.predicted_kw, 100.0 + 1000.0 * 0.999, places=9)

        fc_mid = model.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon_seconds=300, target_quantile=0.5))
        assert fc_mid is not None
        self.assertEqual(backend.calls[-1].quantile_levels, (0.5,))
        self.assertEqual(fc_mid.metadata_dict["quantile_mode"], "native")

        fc_near = model.predict(ctx, ForecastRequest(ctx.as_of_utc, horizon_seconds=300, target_quantile=0.5 + 1e-10))
        assert fc_near is not None
        self.assertEqual(backend.calls[-1].quantile_levels, (0.5,))
        self.assertEqual(fc_near.metadata_dict["quantile_mode"], "native")

    def test_gap_padding_abstentions_zero_lookahead_and_bad_backend_output(self) -> None:
        backend = FakeChronos3Backend()
        model = Chronos3Forecaster(
            Chronos3Config(lookback_seconds=30 * INTERVAL_SECONDS, max_staleness_seconds=900, min_valid_points=12),
            backend=backend,
        )
        ctx = _make_context(25)

        req_gap = ForecastRequest(origin_utc=ctx.as_of_utc + 600, horizon_seconds=3600, target_quantile=0.999)
        fc_gap = model.predict(ctx, req_gap)
        self.assertIsNotNone(fc_gap)
        self.assertEqual(backend.calls[-1].target.size, 27)
        self.assertTrue(np.isnan(backend.calls[-1].target[-1]))
        self.assertTrue(np.isnan(backend.calls[-1].target[-2]))

        calls_before = len(backend.calls)
        stale_req = ForecastRequest(origin_utc=ctx.as_of_utc + 1200, horizon_seconds=3600)
        self.assertIsNone(model.predict(ctx, stale_req))
        self.assertIsNone(model.predict(_make_context(10), ForecastRequest(T0 + 9 * INTERVAL_SECONDS, 3600)))
        self.assertIsNone(
            model.predict(_make_context(15, missing_indices=frozenset(range(15))), ForecastRequest(T0 + 14 * INTERVAL_SECONDS, 3600))
        )
        self.assertEqual(len(backend.calls), calls_before)

        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=ctx.as_of_utc - INTERVAL_SECONDS, horizon_seconds=3600))

        nan_backend = FakeChronos3Backend(handler=lambda _t, _p, _f, h, q: np.full((h, len(q)), np.nan))
        self.assertIsNone(
            Chronos3Forecaster(Chronos3Config(min_valid_points=10), backend=nan_backend).predict(
                ctx, ForecastRequest(ctx.as_of_utc, 3600)
            )
        )
        bad_shape_backend = FakeChronos3Backend(handler=lambda _t, _p, _f, _h, _q: np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            Chronos3Forecaster(Chronos3Config(min_valid_points=10), backend=bad_shape_backend).predict(
                ctx, ForecastRequest(ctx.as_of_utc, 3600)
            )

    def test_zero_lookahead_invariance_with_context_loader(self) -> None:
        base_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, 50.0 + i, 5) for i in range(40))
        origin = T0 + 29 * INTERVAL_SECONDS
        future_mutated = base_pts[:30] + tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, 99_999.0, 5) for i in range(30, 40)
        )
        loader_a = InMemoryContextLoader((InMemorySeriesData(NZ_SERIES, "Pacific/Auckland", base_pts),))
        loader_b = InMemoryContextLoader((InMemorySeriesData(NZ_SERIES, "Pacific/Auckland", future_mutated),))
        backend_a, backend_b = FakeChronos3Backend(), FakeChronos3Backend()
        cfg = Chronos3Config(lookback_seconds=30 * INTERVAL_SECONDS, min_valid_points=10)
        model_a = Chronos3Forecaster(cfg, backend=backend_a)
        model_b = Chronos3Forecaster(cfg, backend=backend_b)
        ctx_a = loader_a.load_context(NZ_SERIES, origin, model_a.spec.history)
        ctx_b = loader_b.load_context(NZ_SERIES, origin, model_b.spec.history)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        self.assertEqual(model_a.predict(ctx_a, req), model_b.predict(ctx_b, req))
        np.testing.assert_array_equal(backend_a.calls[0].target, backend_b.calls[0].target)


class Chronos3CodecBoundaryAndRegistryTest(unittest.TestCase):
    def test_codec_roundtrip_and_corruption_guards(self) -> None:
        cfg = Chronos3Config(
            model_id="amazon/chronos-3-tiny",
            device="cpu",
            lookback_seconds=7 * 86_400,
            max_staleness_seconds=1800,
            min_valid_points=48,
            normalize_by_active_entities=False,
            use_calendar_covariates=False,
        )
        model = Chronos3Forecaster(cfg)
        codec = Chronos3Codec()
        self.assertEqual(codec.model_name, CHRONOS3_TINY_MODEL_NAME)
        self.assertEqual(codec.model_version, CHRONOS3_MODEL_VERSION)
        self.assertEqual(codec.format_version, CHRONOS3_FORMAT_VERSION)

        payload = codec.serialize(model)
        parsed = json.loads(payload.decode("utf-8"))
        self.assertEqual(parsed["format_version"], CHRONOS3_FORMAT_VERSION)

        store = InMemoryForecasterStore(default_registry())
        prov = ArtifactProvenance("chronos3-art-1", (NZ_SERIES,), T0, 3600, 0.999, T0)
        manifest = store.save(model, prov)
        reloaded = store.load("chronos3-art-1").forecaster
        self.assertIsInstance(reloaded, Chronos3Forecaster)
        assert isinstance(reloaded, Chronos3Forecaster)
        self.assertEqual(reloaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "bad-fmt", CHRONOS3_TINY_MODEL_NAME, CHRONOS3_MODEL_VERSION, "99",
            (NZ_SERIES,), T0, 3600, 0.999, HistorySpec(cfg.lookback_seconds),
            T0, "0" * 64, 2,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(payload, bad_manifest)
        for bad_bytes in (
            b"\xff\xfe",
            b"not-json",
            b"[]",
            b'{"format_version":"2","config":{}}',
            b'{"format_version":"1","config":"bad"}',
            b'{"format_version":"1","config":{},"extra":1}',
        ):
            with self.subTest(bad_bytes=bad_bytes), self.assertRaises(ValueError):
                codec.deserialize(bad_bytes, manifest)

    def test_runtime_boundary_and_output_normalization(self) -> None:
        reg = default_registry()
        self.assertIn(CHRONOS3_TINY_MODEL_NAME, reg.names)
        default_created = reg.create(CHRONOS3_TINY_MODEL_NAME)
        self.assertIsInstance(default_created, Chronos3Forecaster)
        created = reg.create(CHRONOS3_TINY_MODEL_NAME, {"lookback_seconds": 86_400, "min_valid_points": 12})
        self.assertIsInstance(created, Chronos3Forecaster)
        assert isinstance(created, Chronos3Forecaster)
        self.assertEqual(created.config.lookback_seconds, 86_400)
        self.assertIsInstance(created.backend, TorchChronos3Backend)
        assert isinstance(created.backend, TorchChronos3Backend)
        self.assertEqual(created.backend.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(created.backend.device, DEFAULT_DEVICE)

        arr2d = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        loads: list[tuple[str, str]] = []
        pipeline = SimpleNamespace(
            predict_quantiles=lambda *, inputs, prediction_length, quantile_levels: np.broadcast_to(
                arr2d, (prediction_length, len(quantile_levels))
            ).copy()
        )

        def _load_pipeline(model_id: str, device: str) -> object:
            loads.append((model_id, device))
            return pipeline

        backend = TorchChronos3Backend(load_pipeline=_load_pipeline)
        first = backend.predict_quantiles(np.ones(8), {}, {}, prediction_length=3, quantile_levels=(0.5, 0.999))
        second = backend.predict_quantiles(np.ones(8), {}, {}, prediction_length=3, quantile_levels=(0.5, 0.999))
        self.assertEqual(loads, [(DEFAULT_MODEL_ID, DEFAULT_DEVICE)])
        np.testing.assert_array_equal(first, arr2d)
        np.testing.assert_array_equal(second, arr2d)

        np.testing.assert_array_equal(normalize_quantile_output(arr2d, 3, 2), arr2d)
        np.testing.assert_array_equal(normalize_quantile_output((arr2d[None, :, :], arr2d[:, 0]), 3, 2), arr2d)
        np.testing.assert_array_equal(normalize_quantile_output(([arr2d[None, :, :]], None), 3, 2), arr2d)
        np.testing.assert_array_equal(normalize_quantile_output(arr2d[None, None, :, :], 3, 2), arr2d)
        with self.assertRaises(ValueError):
            normalize_quantile_output(arr2d, 4, 2)
        with self.assertRaises(ValueError):
            TorchChronos3Backend(model_id="")
        with self.assertRaises(ValueError):
            TorchChronos3Backend(device="")


if __name__ == "__main__":
    unittest.main()
