from __future__ import annotations

from dataclasses import dataclass
import json
import unittest

import numpy as np
from scipy.stats import t as student_t

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.baselines._flowstate_backend import extract_flowstate_quantiles
from forecasting.baselines.flowstate import (
    FLOWSTATE_DEFAULT_MODEL_ID,
    FLOWSTATE_DEFAULT_SCALE_FACTOR,
    FLOWSTATE_FORMAT_VERSION,
    FLOWSTATE_MAX_CONTEXT_STEPS,
    FLOWSTATE_MODEL_NAME,
    FLOWSTATE_QUANTILES,
    FlowStateCodec,
    FlowStateConfig,
    FlowStateForecaster,
    GraniteFlowStateBackend,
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
from forecasting.tests.fakes import FakeFlowStateBackend

T0 = 1_764_547_200
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


@dataclass(frozen=True)
class _RawOutputBox:
    prediction_outputs: object


@dataclass(frozen=True)
class _QuantileOutputBox:
    prediction_outputs: object
    quantile_outputs: object


@dataclass(frozen=True)
class _MissingFlagConfig:
    with_missing: bool
    quantiles: tuple[float, ...] = FLOWSTATE_QUANTILES


class _MissingAwarePredictor:
    def __init__(self, with_missing: bool, output: _QuantileOutputBox, seen: list[np.ndarray]) -> None:
        self.config = _MissingFlagConfig(with_missing)
        self._output = output
        self._seen = seen

    def __call__(self, tensor: object, *, scale_factor: float, prediction_length: int, batch_first: bool) -> _QuantileOutputBox:
        arr = tensor.detach().cpu().numpy().copy()  # type: ignore[attr-defined]
        self._seen.append(arr)
        return self._output


def _make_context(
    points: tuple[HistoryPoint, ...],
    *,
    series: SeriesRef = REF_HP,
    as_of_utc: int | None = None,
    tz: str = "UTC",
) -> ForecastContext:
    end = as_of_utc if as_of_utc is not None else (points[-1].timestamp_utc if points else T0)
    start = points[0].timestamp_utc if points else end
    return ForecastContext(series, end, tz, SeriesHistory(series, start, end, points))


def _dense_points(n_steps: int, *, start_utc: int = T0, base_kw: float = 100.0, entities: int = 10) -> tuple[HistoryPoint, ...]:
    return tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, base_kw + 0.5 * i, entities) for i in range(n_steps))


class FlowStateConfigAndBoundaryTest(unittest.TestCase):
    def test_config_defaults_validation_and_dict_roundtrip(self) -> None:
        cfg = FlowStateConfig()
        self.assertEqual(cfg.model_id, FLOWSTATE_DEFAULT_MODEL_ID)
        self.assertEqual(cfg.context_steps, 512)
        self.assertAlmostEqual(cfg.scale_factor, 24.0 / 288.0, places=12)
        self.assertEqual(cfg.lookback_seconds, 512 * INTERVAL_SECONDS)
        self.assertEqual(cfg.tail_df, 15.0)
        self.assertEqual(FlowStateConfig.from_dict(cfg.to_dict()), cfg)

        bad_cases: list[dict[str, object]] = [
            {"model_id": ""}, {"revision": ""}, {"device": "  "}, {"normalize_by_active_entities": 1},
            {"context_steps": 11}, {"context_steps": 4097}, {"min_valid_steps": 1}, {"min_valid_steps": 5000},
            {"max_staleness_seconds": 150}, {"max_staleness_seconds": -300}, {"scale_factor": 0.0},
            {"tail_df": 3.4}, {"tail_df": 30.1}, {"tail_df": float("nan")},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FlowStateConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FlowStateConfig.from_dict({"model_id": "x"})
        with self.assertRaises(ValueError):
            FlowStateConfig.from_dict({**cfg.to_dict(), "max_gap_steps": 12, "max_missing_fraction": 0.25})
        with self.assertRaises(TypeError):
            FlowStateForecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FlowStateForecaster(backend="bad")  # type: ignore[arg-type]

    def test_registry_and_backend_predictor_caching(self) -> None:
        reg = default_registry()
        self.assertIn(FLOWSTATE_MODEL_NAME, reg.names)
        model = reg.create(FLOWSTATE_MODEL_NAME, {"tail_df": 4.2, "context_steps": 128})
        self.assertIsInstance(model, FlowStateForecaster)
        assert isinstance(model, FlowStateForecaster)
        self.assertEqual(model.config.tail_df, 4.2)
        self.assertEqual(model.config.context_steps, 128)
        with self.assertRaises(ValueError):
            reg.create(FLOWSTATE_MODEL_NAME, {"unknown_key": 1})

        arr = np.zeros((1, 9, 12, 1), dtype=np.float64)
        arr[0, :, 11, 0] = np.linspace(10.0, 18.0, 9)
        loads: list[tuple[str, str | None, str]] = []

        def _load_predictor(model_id: str, revision: str | None, device: str) -> object:
            loads.append((model_id, revision, device))
            return lambda tensor, *, scale_factor, prediction_length, batch_first: _RawOutputBox(arr)

        backend = GraniteFlowStateBackend(revision="r1.1", load_predictor=_load_predictor)
        first = backend.predict_quantiles(np.ones(16, dtype=np.float64), horizon_steps=12, scale_factor=0.1)
        second = backend.predict_quantiles(np.ones(16, dtype=np.float64), horizon_steps=12, scale_factor=0.1)
        self.assertEqual(loads, [(backend.model_id, "r1.1", "cpu")])
        assert first is not None and second is not None
        np.testing.assert_allclose(first[1], second[1])

    def test_backend_output_extraction_and_input_validation(self) -> None:
        arr = np.zeros((1, 9, 16, 1), dtype=np.float64)
        arr[0, :, 11, 0] = np.linspace(10.0, 18.0, 9)
        mean_3d = np.zeros((1, 16, 1), dtype=np.float64)
        for box in (_RawOutputBox(arr), _QuantileOutputBox(mean_3d, arr), _QuantileOutputBox(arr, None)):
            extracted = extract_flowstate_quantiles(box, horizon_steps=12)
            assert extracted is not None
            self.assertEqual(extracted[0], FLOWSTATE_QUANTILES)
            np.testing.assert_allclose(extracted[1], np.linspace(10.0, 18.0, 9))
        self.assertIsNone(extract_flowstate_quantiles(_QuantileOutputBox(mean_3d, arr), horizon_steps=20))
        arr_nan = arr.copy()
        arr_nan[0, 3, 11, 0] = np.nan
        self.assertIsNone(extract_flowstate_quantiles(_RawOutputBox(arr_nan), horizon_steps=12))
        with self.assertRaises(ValueError):
            extract_flowstate_quantiles(np.zeros((1, 9, 12)), horizon_steps=12)
        with self.assertRaises(ValueError):
            extract_flowstate_quantiles(np.zeros((1, 5, 12, 1)), horizon_steps=12)

        backend = GraniteFlowStateBackend(revision="r1.1", device="cpu")
        self.assertEqual(backend.revision, "r1.1")
        self.assertEqual(backend.device, "cpu")
        for bad_vals in (
            np.array([], dtype=np.float64),
            np.array([np.nan, np.nan], dtype=np.float64),
            np.array([1.0, np.inf], dtype=np.float64),
            np.array([1.0, -np.inf], dtype=np.float64),
        ):
            with self.subTest(bad_vals=bad_vals), self.assertRaises(ValueError):
                backend.predict_quantiles(bad_vals, horizon_steps=12, scale_factor=0.1)
        with self.assertRaises(ValueError):
            backend.predict_quantiles(np.array([1.0, 2.0]), horizon_steps=12, scale_factor=0.0)

        seen_tensors: list[np.ndarray] = []
        box = _QuantileOutputBox(mean_3d, arr)
        nan_vals = np.array([10.0, np.nan, np.nan, 14.0], dtype=np.float64)
        aware_backend = GraniteFlowStateBackend(
            load_predictor=lambda _m, _r, _d: _MissingAwarePredictor(True, box, seen_tensors)
        )
        res_nan = aware_backend.predict_quantiles(nan_vals, horizon_steps=12, scale_factor=0.1)
        assert res_nan is not None
        self.assertEqual(len(seen_tensors), 1)
        self.assertTrue(np.isnan(seen_tensors[0][1, 0, 0]))
        self.assertTrue(np.isnan(seen_tensors[0][2, 0, 0]))

        no_missing_backend = GraniteFlowStateBackend(
            load_predictor=lambda _m, _r, _d: _MissingAwarePredictor(False, box, seen_tensors)
        )
        self.assertIsNone(no_missing_backend.predict_quantiles(nan_vals, horizon_steps=12, scale_factor=0.1))
        self.assertEqual(len(seen_tensors), 1)
        self.assertIsNotNone(no_missing_backend.predict_quantiles(np.array([10.0, 14.0]), horizon_steps=12, scale_factor=0.1))


class FlowStateGridAndAbstentionTest(unittest.TestCase):
    def test_dense_grid_caps_at_4096_and_preserves_native_nans_across_gaps(self) -> None:
        backend = FakeFlowStateBackend()
        model = FlowStateForecaster(
            backend=backend, context_steps=FLOWSTATE_MAX_CONTEXT_STEPS, normalize_by_active_entities=False
        )
        pts = _dense_points(4200, base_kw=50.0)
        ctx = _make_context(pts)
        req = ForecastRequest(pts[-1].timestamp_utc, horizon_seconds=3600, target_quantile=0.50)
        fc = model.predict(ctx, req)
        assert fc is not None
        self.assertEqual(len(backend.calls), 1)
        seen_vals, seen_h, seen_sf = backend.calls[0]
        self.assertEqual(seen_vals.size, 4096)
        self.assertEqual(seen_h, 12)
        self.assertAlmostEqual(seen_sf, FLOWSTATE_DEFAULT_SCALE_FACTOR, places=12)
        self.assertEqual(fc.metadata_dict["context_steps"], "4096")
        self.assertEqual(fc.metadata_dict["missing_steps"], "0")

        gapped = list(_dense_points(40, base_kw=10.0))
        gapped[10] = HistoryPoint(gapped[10].timestamp_utc, None, 0)
        gapped[11] = HistoryPoint(gapped[11].timestamp_utc, None, 0)
        fc_gap = model.predict(_make_context(tuple(gapped)), ForecastRequest(gapped[-1].timestamp_utc, 3600, 0.50))
        assert fc_gap is not None
        gap_vals = backend.calls[1][0]
        self.assertEqual(gap_vals.size, 40)
        self.assertTrue(np.isnan(gap_vals[10]))
        self.assertTrue(np.isnan(gap_vals[11]))
        self.assertAlmostEqual(gap_vals[9], 14.5, places=9)
        self.assertAlmostEqual(gap_vals[12], 16.0, places=9)
        self.assertEqual(fc_gap.metadata_dict["valid_steps"], "38")
        self.assertEqual(fc_gap.metadata_dict["missing_steps"], "2")

        sparse = [
            HistoryPoint(p.timestamp_utc, None, 0) if (i % 2 == 1 and 0 < i < 79) else p
            for i, p in enumerate(_dense_points(80, base_kw=20.0))
        ]
        fc_sparse = model.predict(_make_context(tuple(sparse)), ForecastRequest(sparse[-1].timestamp_utc, 3600, 0.50))
        assert fc_sparse is not None
        sparse_vals = backend.calls[2][0]
        self.assertEqual(fc_sparse.metadata_dict["valid_steps"], "41")
        self.assertEqual(fc_sparse.metadata_dict["missing_steps"], "39")
        self.assertTrue(np.isnan(sparse_vals[1]))
        self.assertTrue(np.isfinite(sparse_vals[0]))
        self.assertTrue(np.isfinite(sparse_vals[-1]))

    def test_upstream_outage_walk_forward_resumes_immediately_after_recovery(self) -> None:
        backend = FakeFlowStateBackend()
        model = FlowStateForecaster(backend=backend)
        full = list(_dense_points(700, base_kw=100.0))
        outage_start, outage_len = 100, 36
        for i in range(outage_start, outage_start + outage_len):
            full[i] = HistoryPoint(full[i].timestamp_utc, None, 0)

        abstentions = 0
        post_recovery_abstentions = 0
        for idx in range(outage_start - 1, len(full)):
            window_start = max(0, idx - 512)
            ctx = _make_context(tuple(full[window_start : idx + 1]), as_of_utc=full[idx].timestamp_utc)
            fc = model.predict(ctx, ForecastRequest(full[idx].timestamp_utc, 3600, 0.999))
            if fc is None:
                abstentions += 1
                if idx >= outage_start + outage_len:
                    post_recovery_abstentions += 1
        self.assertEqual(abstentions, outage_len - 12)
        self.assertEqual(post_recovery_abstentions, 0)

        recovery_idx = outage_start + outage_len
        rec_ctx = _make_context(tuple(full[: recovery_idx + 1]), as_of_utc=full[recovery_idx].timestamp_utc)
        rec_backend = FakeFlowStateBackend()
        rec_fc = FlowStateForecaster(backend=rec_backend).predict(
            rec_ctx, ForecastRequest(full[recovery_idx].timestamp_utc, 3600, 0.999)
        )
        assert rec_fc is not None
        self.assertEqual(rec_fc.metadata_dict["valid_steps"], str(outage_start + 1))
        self.assertEqual(rec_fc.metadata_dict["missing_steps"], str(outage_len))
        self.assertEqual(rec_fc.metadata_dict["staleness_seconds"], "0")
        self.assertTrue(np.all(np.isnan(rec_backend.calls[0][0][outage_start : outage_start + outage_len])))

    def test_trailing_staleness_shifts_horizon_without_forward_fill_and_abstains_on_violations(self) -> None:
        backend = FakeFlowStateBackend()
        model = FlowStateForecaster(
            backend=backend, normalize_by_active_entities=False,
            min_valid_steps=20, max_staleness_seconds=600,
        )
        base = list(_dense_points(30, base_kw=20.0))
        base[-1] = HistoryPoint(base[-1].timestamp_utc, None, 0)
        base[-2] = HistoryPoint(base[-2].timestamp_utc, None, 0)
        origin = base[-1].timestamp_utc
        fc = model.predict(_make_context(tuple(base), as_of_utc=origin), ForecastRequest(origin, 3600, 0.50))
        assert fc is not None
        self.assertEqual(backend.calls[0][0].size, 28)
        self.assertEqual(backend.calls[0][1], 14)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")

        too_stale = list(base)
        too_stale[-3] = HistoryPoint(too_stale[-3].timestamp_utc, None, 0)
        self.assertIsNone(model.predict(_make_context(tuple(too_stale), as_of_utc=origin), ForecastRequest(origin, 3600, 0.50)))

        self.assertIsNone(model.predict(_make_context(_dense_points(10)), ForecastRequest(T0 + 9 * 300, 3600, 0.50)))
        self.assertIsNone(model.predict(_make_context(()), ForecastRequest(T0, 3600, 0.50)))
        none_model = FlowStateForecaster(backend=FakeFlowStateBackend(return_none=True))
        self.assertIsNone(none_model.predict(_make_context(_dense_points(30)), ForecastRequest(T0 + 29 * 300, 3600, 0.50)))


class FlowStateTailNormalizationAndCodecTest(unittest.TestCase):
    def test_linear_interpolation_and_exact_student_t_tail_recovery(self) -> None:
        df, mu, sigma = 4.0, 200.0, 12.5
        t_vals = np.asarray([mu + sigma * float(student_t.ppf(q, df)) for q in FLOWSTATE_QUANTILES], dtype=np.float64)
        backend = FakeFlowStateBackend(custom_fn=lambda _v, _h, _s: (FLOWSTATE_QUANTILES, t_vals))
        model = FlowStateForecaster(backend=backend, normalize_by_active_entities=False, tail_df=df)
        pts = _dense_points(30, base_kw=mu)
        ctx = _make_context(pts)
        origin = pts[-1].timestamp_utc

        fc_mid = model.predict(ctx, ForecastRequest(origin, 3600, 0.75))
        assert fc_mid is not None
        self.assertAlmostEqual(fc_mid.predicted_kw, 0.5 * (t_vals[6] + t_vals[7]), places=9)
        self.assertEqual(fc_mid.metadata_dict["tail_extrapolated"], "false")

        for q in (0.95, 0.99, 0.999, 0.05, 0.01):
            fc = model.predict(ctx, ForecastRequest(origin, 3600, q))
            assert fc is not None
            self.assertAlmostEqual(fc.predicted_kw, mu + sigma * float(student_t.ppf(q, df)), places=6)
            self.assertEqual(fc.metadata_dict["tail_extrapolated"], "true")

    def test_tail_df_monotonicity_steep_slope_crossing_and_degenerate_constant(self) -> None:
        pts = _dense_points(30, base_kw=100.0)
        ctx = _make_context(pts)
        origin = pts[-1].timestamp_utc
        steep = np.array([80.0, 85.0, 90.0, 95.0, 100.0, 104.0, 108.0, 112.0, 130.0], dtype=np.float64)
        preds_by_df: list[float] = []
        for df in (3.5, 4.0, 4.5):
            model = FlowStateForecaster(
                backend=FakeFlowStateBackend(custom_fn=lambda _v, _h, _s: (FLOWSTATE_QUANTILES, steep)),
                normalize_by_active_entities=False, tail_df=df,
            )
            fc = model.predict(ctx, ForecastRequest(origin, 3600, 0.999))
            assert fc is not None
            preds_by_df.append(fc.predicted_kw)
        self.assertGreater(preds_by_df[0], preds_by_df[1])
        self.assertGreater(preds_by_df[1], preds_by_df[2])

        crossed = np.array([10.0, 12.0, 11.0, 14.0, 15.0, 16.0, 18.0, 17.0, 20.0], dtype=np.float64)
        m_cross = FlowStateForecaster(
            backend=FakeFlowStateBackend(custom_fn=lambda _v, _h, _s: (FLOWSTATE_QUANTILES, crossed)),
            normalize_by_active_entities=False,
        )
        qs = (0.05, 0.10, 0.50, 0.80, 0.90, 0.95, 0.999)
        vals = [m_cross.predict(ctx, ForecastRequest(origin, 3600, q)) for q in qs]
        self.assertTrue(all(v is not None for v in vals))
        nums = [v.predicted_kw for v in vals if v is not None]
        self.assertEqual(nums, sorted(nums))

        const_q = np.full(9, 42.0, dtype=np.float64)
        m_const = FlowStateForecaster(
            backend=FakeFlowStateBackend(custom_fn=lambda _v, _h, _s: (FLOWSTATE_QUANTILES, const_q)),
            normalize_by_active_entities=False,
        )
        fc_const = m_const.predict(ctx, ForecastRequest(origin, 3600, 0.999))
        assert fc_const is not None
        self.assertEqual(fc_const.predicted_kw, 42.0)

    def test_active_entities_normalization_signed_loads_and_zero_lookahead(self) -> None:
        pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, 20.0 * (5 if i < 15 else 10), 5 if i < 15 else 10)
            for i in range(30)
        )
        origin = pts[-1].timestamp_utc
        backend = FakeFlowStateBackend(offsets=(0.0,) * 9)
        m_norm = FlowStateForecaster(backend=backend, normalize_by_active_entities=True)
        fc_norm = m_norm.predict(_make_context(pts), ForecastRequest(origin, 3600, 0.999))
        assert fc_norm is not None
        np.testing.assert_allclose(backend.calls[0][0], np.full(30, 20.0))
        self.assertAlmostEqual(fc_norm.predicted_kw, 200.0, places=9)
        self.assertEqual(fc_norm.metadata_dict["scale_active_entities"], "10")

        neg_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, -15.0 - 0.1 * i, 1) for i in range(30))
        neg_backend = FakeFlowStateBackend(offsets=tuple(-2.0 + 0.5 * i for i in range(9)))
        m_raw = FlowStateForecaster(backend=neg_backend, normalize_by_active_entities=False)
        fc_neg = m_raw.predict(_make_context(neg_pts, series=REF_NZ), ForecastRequest(neg_pts[-1].timestamp_utc, 3600, 0.50))
        assert fc_neg is not None
        self.assertLess(fc_neg.predicted_kw, 0.0)
        self.assertEqual(fc_neg.metadata_dict["scale_active_entities"], "none")

        future_ctx = _make_context(pts, as_of_utc=origin + INTERVAL_SECONDS)
        with self.assertRaises(ValueError):
            m_norm.predict(future_ctx, ForecastRequest(origin, 3600, 0.999))

    def test_codec_utf8_json_roundtrip_and_strict_rejections(self) -> None:
        cfg = FlowStateConfig(
            model_id="ibm-granite/granite-timeseries-flowstate-r1", revision="r1.1",
            context_steps=512, min_valid_steps=16, max_staleness_seconds=1800,
            normalize_by_active_entities=False, scale_factor=0.1, tail_df=3.75, device="cpu",
        )
        model = FlowStateForecaster(config=cfg)
        codec = FlowStateCodec()
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], FLOWSTATE_FORMAT_VERSION)
        self.assertEqual(parsed["config"], cfg.to_dict())

        store = InMemoryForecasterStore(default_registry())
        store.save(model, ArtifactProvenance("fs-art-1", (REF_HP,), T0, 3600, 0.999, T0))
        loaded = store.load("fs-art-1").forecaster
        assert isinstance(loaded, FlowStateForecaster)
        self.assertEqual(loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        good_manifest = ArtifactManifest(
            "fs-art-1", FLOWSTATE_MODEL_NAME, "1", FLOWSTATE_FORMAT_VERSION, (REF_HP,), T0, 3600, 0.999,
            HistorySpec(cfg.lookback_seconds), T0, "0" * 64, len(raw),
        )
        bad_manifest = ArtifactManifest(
            "fs-art-1", FLOWSTATE_MODEL_NAME, "1", "1", (REF_HP,), T0, 3600, 0.999,
            HistorySpec(cfg.lookback_seconds), T0, "0" * 64, len(raw),
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_bytes in (
            b"\xff\xfe",
            b"{bad",
            b"[]",
            b'{"format_version":"1","config":{}}',
            json.dumps({"format_version": FLOWSTATE_FORMAT_VERSION}).encode("utf-8"),
        ):
            with self.subTest(bad_bytes=bad_bytes), self.assertRaises(ValueError):
                codec.deserialize(bad_bytes, good_manifest)


if __name__ == "__main__":
    unittest.main()
