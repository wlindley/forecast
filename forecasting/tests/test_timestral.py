from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from types import SimpleNamespace
import unittest
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import t as student_t

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.baselines.timestral import (
    DEFAULT_LOOKBACK_SECONDS,
    DEFAULT_MODEL_ID,
    MAX_CONTEXT_STEPS,
    TIMESTRAL_5M_MODEL_ID,
    TIMESTRAL_FORMAT_VERSION,
    TIMESTRAL_MODEL_NAME,
    TIMESTRAL_MODEL_VERSION,
    TIMESTRAL_QUANTILE_LEVELS,
    TimestralCodec,
    TimestralConfig,
    TimestralForecaster,
    TimestralInferenceInput,
    TimestralQuantileForecast,
    TorchTimestralBackend,
    extract_horizon_quantiles,
    extract_target_quantile,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    CovariatePoint,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeTimestralBackend

HP_REF = SeriesRef("heatpump", "fleet_total")
NZ_REF = SeriesRef("nz_emi", "total", "NZ")
T0 = int(datetime(2025, 12, 8, 12, 0, tzinfo=timezone.utc).timestamp())


def _build_context(
    ref: SeriesRef,
    as_of_utc: int,
    points: tuple[HistoryPoint, ...],
    *,
    tz_name: str = "UTC",
    target_as_of_utc: int | None = None,
    covariates: tuple[tuple[str, tuple[CovariatePoint, ...]], ...] = (),
) -> ForecastContext:
    t_end = as_of_utc if target_as_of_utc is None else target_as_of_utc
    t_start = points[0].timestamp_utc if points else t_end + INTERVAL_SECONDS
    hist = SeriesHistory(ref, t_start, t_end, points, covariates=covariates)
    return ForecastContext(ref, as_of_utc, tz_name, hist)


def _uniform_points(
    end_utc: int, count: int, *, value: float = 100.0, active_entities: int = 10, skip_offsets: frozenset[int] = frozenset()
) -> tuple[HistoryPoint, ...]:
    start = end_utc - (count - 1) * INTERVAL_SECONDS
    pts: list[HistoryPoint] = []
    for i in range(count):
        ts = start + i * INTERVAL_SECONDS
        if i in skip_offsets:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            pts.append(HistoryPoint(ts, value + float(i) * 0.1, active_entities))
    return tuple(pts)


class TimestralPreprocessingAndConfigTest(unittest.TestCase):
    def test_config_validation_and_5m_override(self) -> None:
        default_fc = TimestralForecaster()
        self.assertEqual(default_fc.spec.name, TIMESTRAL_MODEL_NAME)
        self.assertEqual(default_fc.spec.version, TIMESTRAL_MODEL_VERSION)
        self.assertEqual(default_fc.config.model_id, DEFAULT_MODEL_ID)
        self.assertEqual(default_fc.spec.history.lookback_seconds, DEFAULT_LOOKBACK_SECONDS)
        self.assertIn("Modified MIT", default_fc.spec.description)

        fc_5m = TimestralForecaster(
            model_id=TIMESTRAL_5M_MODEL_ID,
            lookback_seconds=(MAX_CONTEXT_STEPS + 100) * INTERVAL_SECONDS,
            tail_method="pareto",
            student_t_df=5.0,
            local_files_only=True,
        )
        self.assertEqual(fc_5m.config.model_id, TIMESTRAL_5M_MODEL_ID)
        self.assertEqual(fc_5m.config.effective_lookback_steps, MAX_CONTEXT_STEPS)
        self.assertEqual(fc_5m.spec.history.lookback_seconds, MAX_CONTEXT_STEPS * INTERVAL_SECONDS)

        for bad_kwargs in (
            {"model_id": "  "}, {"lookback_seconds": 0}, {"lookback_seconds": 150},
            {"max_staleness_seconds": -300}, {"min_valid_points": 0}, {"normalize_by_active_entities": 1},
            {"use_calendar_covariates": "yes"}, {"local_files_only": 0}, {"tail_method": "gaussian"},
            {"student_t_df": 1.0}, {"device": ""}, {"unknown_key": 1},
        ):
            with self.assertRaises(ValueError):
                TimestralForecaster(**bad_kwargs)
        with self.assertRaises(TypeError):
            TimestralForecaster("bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TimestralForecaster(backend="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TimestralConfig.from_dict({"model_id": DEFAULT_MODEL_ID})
        with self.assertRaises(ValueError):
            TimestralQuantileForecast((), ())
        with self.assertRaises(ValueError):
            TimestralQuantileForecast((0.5, 0.5), (1.0, 2.0))
        with self.assertRaises(ValueError):
            TimestralInferenceInput(DEFAULT_MODEL_ID, np.empty(0, dtype=np.float32), 12)
        with self.assertRaises(ValueError):
            TimestralInferenceInput(
                DEFAULT_MODEL_ID, np.ones(4, dtype=np.float32), 2, known_covariates=np.ones((5, 5), dtype=np.float32)
            )
        with self.assertRaises(ValueError):
            TimestralInferenceInput(
                DEFAULT_MODEL_ID, np.ones(4, dtype=np.float32), 2, past_covariates=np.ones((1, 3), dtype=np.float32)
            )

    def test_dense_grid_nan_preservation_context_cap_and_zero_lookahead(self) -> None:
        backend = FakeTimestralBackend()
        fc = TimestralForecaster(lookback_seconds=40 * INTERVAL_SECONDS, min_valid_points=10, backend=backend)
        pts = _uniform_points(T0, 60, value=50.0, active_entities=5, skip_offsets=frozenset({25, 45}))
        ctx = _build_context(HP_REF, T0, pts)
        out = fc.predict(ctx, ForecastRequest(T0, 3600, 0.50))
        self.assertIsNotNone(out)
        self.assertEqual(len(backend.calls), 1)
        call = backend.calls[0]
        self.assertEqual(call.context_values.shape, (40,))
        self.assertEqual(call.prediction_length, 12)
        self.assertTrue(math.isnan(float(call.context_values[5])))
        self.assertTrue(math.isnan(float(call.context_values[25])))
        self.assertTrue(math.isfinite(float(call.context_values[-1])))

        delayed_pts = _uniform_points(T0 - 600, 32, value=50.0, active_entities=5)
        delayed_ctx = _build_context(HP_REF, T0, delayed_pts, target_as_of_utc=T0 - 600)
        out_delayed = fc.predict(delayed_ctx, ForecastRequest(T0 + 300, 3600, 0.50))
        self.assertIsNotNone(out_delayed)
        delayed_call = backend.calls[1]
        self.assertEqual(delayed_call.context_values.shape, (34,))
        self.assertTrue(math.isnan(float(delayed_call.context_values[-1])))
        self.assertTrue(math.isnan(float(delayed_call.context_values[-2])))
        self.assertEqual(delayed_call.prediction_length, 13)

        with self.assertRaises(ValueError):
            fc.predict(ctx, ForecastRequest(T0 - INTERVAL_SECONDS, 3600, 0.999))

    def test_active_entities_scaling_and_negative_loads(self) -> None:
        backend = FakeTimestralBackend(spread=0.0)
        fc_norm = TimestralForecaster(lookback_seconds=40 * INTERVAL_SECONDS, min_valid_points=8, backend=backend)
        start = T0 - 31 * INTERVAL_SECONDS
        pts = tuple(
            HistoryPoint(start + i * INTERVAL_SECONDS, -2.5 * (10 + i), 10 + i)
            for i in range(32)
        )
        ctx = _build_context(HP_REF, T0, pts)
        pred_norm = fc_norm.predict(ctx, ForecastRequest(T0, 3600, 0.50))
        assert pred_norm is not None
        np.testing.assert_allclose(backend.calls[0].context_values, -2.5, atol=1e-5)
        self.assertAlmostEqual(pred_norm.predicted_kw, -2.5 * 41, places=4)
        self.assertEqual(pred_norm.metadata_dict["scale_active_entities"], "41")

        backend_raw = FakeTimestralBackend(spread=0.0)
        fc_raw = TimestralForecaster(
            lookback_seconds=40 * INTERVAL_SECONDS,
            min_valid_points=8,
            normalize_by_active_entities=False,
            backend=backend_raw,
        )
        pred_raw = fc_raw.predict(ctx, ForecastRequest(T0, 3600, 0.50))
        assert pred_raw is not None
        self.assertAlmostEqual(pred_raw.predicted_kw, -2.5 * 41, places=4)
        self.assertEqual(pred_raw.metadata_dict["scale_active_entities"], "none")

    def test_calendar_covariates_dst_and_past_covariates(self) -> None:
        dst_origin = int(datetime(2025, 9, 27, 14, 0, tzinfo=timezone.utc).timestamp())
        pts = _uniform_points(dst_origin, 36, value=100.0, active_entities=2)
        cov_pts = (CovariatePoint(dst_origin - 300, 14.5), CovariatePoint(dst_origin, 15.0))
        ctx = _build_context(NZ_REF, dst_origin, pts, tz_name="Pacific/Auckland", covariates=(("temp_c", cov_pts),))

        backend = FakeTimestralBackend()
        fc = TimestralForecaster(lookback_seconds=36 * INTERVAL_SECONDS, min_valid_points=10, backend=backend)
        res = fc.predict(ctx, ForecastRequest(dst_origin, 3600, 0.50))
        self.assertIsNotNone(res)
        call = backend.calls[0]
        assert call.known_covariates is not None and call.past_covariates is not None
        self.assertEqual(call.known_covariates.shape, (5, 36 + 12))
        self.assertTrue(np.all(np.isfinite(call.known_covariates)))
        self.assertTrue(set(call.known_covariates[4].tolist()).issubset({0.0, 1.0}))
        target_local = datetime.fromtimestamp(dst_origin + 3600, tz=ZoneInfo("Pacific/Auckland"))
        expected_wknd = 1.0 if target_local.weekday() >= 5 else 0.0
        self.assertEqual(float(call.known_covariates[4, -1]), expected_wknd)
        self.assertEqual(call.past_covariates.shape, (1, 36))
        self.assertTrue(math.isnan(float(call.past_covariates[0, 0])))
        self.assertAlmostEqual(float(call.past_covariates[0, -1]), 15.0, places=5)

        backend_nocov = FakeTimestralBackend()
        fc_nocov = TimestralForecaster(
            lookback_seconds=36 * INTERVAL_SECONDS, min_valid_points=10, use_calendar_covariates=False, backend=backend_nocov
        )
        fc_nocov.predict(ctx, ForecastRequest(dst_origin, 3600, 0.50))
        self.assertIsNone(backend_nocov.calls[0].known_covariates)


class TimestralQuantileAbstentionAndCodecTest(unittest.TestCase):
    def test_linear_interpolation_student_t_and_pareto_extrapolation(self) -> None:
        df = 4.5
        t_vals = tuple(100.0 + 10.0 * float(student_t.ppf(q, df)) for q in TIMESTRAL_QUANTILE_LEVELS)
        t_fc = TimestralQuantileForecast(TIMESTRAL_QUANTILE_LEVELS, t_vals)

        v50, ext50, _, _, _ = extract_target_quantile(t_fc, 0.50, tail_method="student_t", student_t_df=df)
        self.assertFalse(ext50)
        self.assertAlmostEqual(v50, 100.0, places=6)

        v97, ext97, _, _, _ = extract_target_quantile(t_fc, 0.97, tail_method="student_t", student_t_df=df)
        self.assertFalse(ext97)
        expected_v97 = 0.5 * (t_vals[-2] + t_vals[-1])
        self.assertAlmostEqual(v97, expected_v97, places=6)

        v99, ext99, _, _, _ = extract_target_quantile(t_fc, 0.99, tail_method="student_t", student_t_df=df)
        self.assertFalse(ext99)
        self.assertAlmostEqual(v99, t_vals[-1], places=6)
        self.assertEqual(TimestralConfig().student_t_df, 15.0)

        v999_t, ext_t, _, _, q99_t = extract_target_quantile(t_fc, 0.999, tail_method="student_t", student_t_df=df)
        self.assertTrue(ext_t)
        self.assertAlmostEqual(v999_t, 100.0 + 10.0 * float(student_t.ppf(0.999, df)), places=5)
        v995_t, _, _, _, _ = extract_target_quantile(t_fc, 0.995, tail_method="student_t", student_t_df=df)
        self.assertLess(q99_t, v995_t)
        self.assertLess(v995_t, v999_t)

        v001_t, ext_lo, _, _, _ = extract_target_quantile(t_fc, 0.001, tail_method="student_t", student_t_df=df)
        self.assertTrue(ext_lo)
        self.assertAlmostEqual(v001_t, 100.0 + 10.0 * float(student_t.ppf(0.001, df)), places=5)

        alpha = 4.0
        p_vals = tuple(
            50.0 + 5.0 * (math.pow(0.5 / (1.0 - q), 1.0 / alpha) - 1.0) if q >= 0.5 else 50.0 - 5.0 * (0.5 - q)
            for q in TIMESTRAL_QUANTILE_LEVELS
        )
        p_fc = TimestralQuantileForecast(TIMESTRAL_QUANTILE_LEVELS, p_vals)
        v999_p, ext_p, _, _, _ = extract_target_quantile(p_fc, 0.999, tail_method="pareto", student_t_df=df)
        self.assertTrue(ext_p)
        self.assertGreater(v999_p, p_vals[-1])

        flat_fc = TimestralQuantileForecast(TIMESTRAL_QUANTILE_LEVELS, (42.0,) * len(TIMESTRAL_QUANTILE_LEVELS))
        for method in ("student_t", "pareto"):
            v_flat, _, _, _, _ = extract_target_quantile(flat_fc, 0.999, tail_method=method, student_t_df=df)
            self.assertEqual(v_flat, 42.0)

        crossing = TimestralQuantileForecast((0.01, 0.50, 0.95, 0.99), (10.0, 20.0, 25.0, 22.0))
        v_cross, _, _, _, q99_c = extract_target_quantile(crossing, 0.99, tail_method="student_t", student_t_df=df)
        self.assertEqual(v_cross, 25.0)
        self.assertEqual(q99_c, 25.0)

    def test_abstention_on_staleness_and_insufficient_valid_points(self) -> None:
        backend = FakeTimestralBackend()
        fc = TimestralForecaster(
            lookback_seconds=40 * INTERVAL_SECONDS, max_staleness_seconds=900, min_valid_points=10, backend=backend
        )
        empty_ctx = _build_context(HP_REF, T0, ())
        self.assertIsNone(fc.predict(empty_ctx, ForecastRequest(T0, 3600, 0.999)))

        all_none = tuple(HistoryPoint(T0 - i * INTERVAL_SECONDS, None, 0) for i in range(19, -1, -1))
        self.assertIsNone(fc.predict(_build_context(HP_REF, T0, all_none), ForecastRequest(T0, 3600, 0.999)))

        stale_pts = _uniform_points(T0 - 1200, 20, value=100.0)
        self.assertIsNone(
            fc.predict(_build_context(HP_REF, T0, stale_pts, target_as_of_utc=T0 - 1200), ForecastRequest(T0, 3600, 0.999))
        )

        sparse_pts = _uniform_points(T0, 20, value=100.0, skip_offsets=frozenset(range(12)))
        self.assertIsNone(fc.predict(_build_context(HP_REF, T0, sparse_pts), ForecastRequest(T0, 3600, 0.999)))
        self.assertEqual(len(backend.calls), 0)

        boundary_pts = _uniform_points(T0 - 900, 12, value=100.0)
        ok_fc = fc.predict(
            _build_context(HP_REF, T0, boundary_pts, target_as_of_utc=T0 - 900), ForecastRequest(T0, 3600, 0.999)
        )
        self.assertIsNotNone(ok_fc)
        self.assertEqual(len(backend.calls), 1)

    def test_torch_backend_caching_and_horizon_extraction(self) -> None:
        arr = np.zeros((1, 1, 12, len(TIMESTRAL_QUANTILE_LEVELS)), dtype=np.float32)
        arr[0, 0, 11, :] = np.linspace(10.0, 30.0, len(TIMESTRAL_QUANTILE_LEVELS))
        extracted = extract_horizon_quantiles(SimpleNamespace(quantiles=arr, quantile_levels=TIMESTRAL_QUANTILE_LEVELS), 12)
        self.assertEqual(extracted.quantile_levels, TIMESTRAL_QUANTILE_LEVELS)
        self.assertAlmostEqual(extracted.values[0], 10.0, places=5)
        self.assertAlmostEqual(extracted.values[-1], 30.0, places=5)

        with self.assertRaises(ValueError):
            extract_horizon_quantiles(np.zeros((1, 12, 21)), 12)
        with self.assertRaises(ValueError):
            extract_horizon_quantiles(np.zeros((1, 1, 4, 21)), 12)

        loads: list[tuple[str, str, bool]] = []
        fake_model = SimpleNamespace(
            forecast=lambda ctx, **kw: SimpleNamespace(quantiles=arr, quantile_levels=TIMESTRAL_QUANTILE_LEVELS)
        )

        def _load_model(model_id: str, device: str, local_files_only: bool) -> object:
            loads.append((model_id, device, local_files_only))
            return fake_model

        backend = TorchTimestralBackend(load_model=_load_model)
        inp = TimestralInferenceInput(DEFAULT_MODEL_ID, np.ones(32, dtype=np.float32), 12)
        first = backend.predict_quantiles(inp)
        second = backend.predict_quantiles(inp)
        self.assertEqual(loads, [(DEFAULT_MODEL_ID, "cpu", False)])
        self.assertEqual(first, second)

    def test_codec_roundtrip_errors_and_registry_integration(self) -> None:
        reg = default_registry()
        self.assertIn(TIMESTRAL_MODEL_NAME, reg.names)

        created = reg.create(TIMESTRAL_MODEL_NAME, {"model_id": TIMESTRAL_5M_MODEL_ID, "tail_method": "pareto"})
        assert isinstance(created, TimestralForecaster)
        self.assertEqual(created.config.model_id, TIMESTRAL_5M_MODEL_ID)
        self.assertEqual(created.config.tail_method, "pareto")

        store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("ts-5m-1", (HP_REF,), T0, 3600, 0.999, T0 + 10)
        store.save(created, prov)
        reloaded = store.load("ts-5m-1").forecaster
        assert isinstance(reloaded, TimestralForecaster)
        self.assertEqual(reloaded.config, created.config)

        codec = TimestralCodec()
        self.assertEqual(
            (codec.model_name, codec.model_version, codec.format_version),
            (TIMESTRAL_MODEL_NAME, TIMESTRAL_MODEL_VERSION, TIMESTRAL_FORMAT_VERSION),
        )
        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())

        valid_payload = codec.serialize(created)
        manifest = ArtifactManifest(
            "ts-m", TIMESTRAL_MODEL_NAME, TIMESTRAL_MODEL_VERSION, TIMESTRAL_FORMAT_VERSION,
            (HP_REF,), T0, 3600, 0.999, HistorySpec(3600), T0, "0" * 64, len(valid_payload),
        )
        bad_manifest = ArtifactManifest(
            "ts-m", TIMESTRAL_MODEL_NAME, TIMESTRAL_MODEL_VERSION, "2",
            (HP_REF,), T0, 3600, 0.999, HistorySpec(3600), T0, "0" * 64, len(valid_payload),
        )
        with self.assertRaises(ValueError):
            codec.deserialize(valid_payload, bad_manifest)
        with self.assertRaises(ValueError):
            codec.deserialize(json.dumps({"format_version": "99", "config": {}}).encode("utf-8"), manifest)
        with self.assertRaises(ValueError):
            codec.deserialize(json.dumps({"format_version": "1", "config": {"model_id": "x"}}).encode("utf-8"), manifest)


if __name__ == "__main__":
    unittest.main()
