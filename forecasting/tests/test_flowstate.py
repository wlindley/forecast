from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._flowstate_backend import extract_flowstate_quantiles
from forecasting.baselines.flowstate import (
    FLOWSTATE_DEFAULT_MODEL_ID,
    FLOWSTATE_DEFAULT_SCALE_FACTOR,
    FLOWSTATE_MAX_CONTEXT_STEPS,
    FLOWSTATE_MODEL_NAME,
    FLOWSTATE_OPTIONAL_DEPS,
    FLOWSTATE_QUANTILES,
    FlowStateConfig,
    FlowStateForecaster,
    GraniteFlowStateBackend,
)
from forecasting.models import ForecastContext, ForecastRequest, HistoryPoint, SeriesHistory, SeriesRef
from forecasting.registry import default_registry
from forecasting.tests.fakes import FakeFlowStateBackend

T0 = 1_764_547_200
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


@dataclass(frozen=True)
class _RawOutputBox:
    prediction_outputs: object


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
        self.assertEqual(cfg.context_steps, FLOWSTATE_MAX_CONTEXT_STEPS)
        self.assertAlmostEqual(cfg.scale_factor, 24.0 / 288.0, places=12)
        self.assertEqual(cfg.lookback_seconds, FLOWSTATE_MAX_CONTEXT_STEPS * INTERVAL_SECONDS)
        self.assertEqual(FlowStateConfig.from_dict(cfg.to_dict()), cfg)

        bad_cases: list[dict[str, object]] = [
            {"model_id": ""}, {"revision": ""}, {"device": "  "}, {"normalize_by_active_entities": 1},
            {"context_steps": 11}, {"context_steps": 4097}, {"min_valid_steps": 1}, {"min_valid_steps": 5000},
            {"max_staleness_seconds": 150}, {"max_staleness_seconds": -300}, {"max_gap_steps": -1},
            {"max_missing_fraction": -0.01}, {"max_missing_fraction": 1.0}, {"scale_factor": 0.0},
            {"tail_df": 3.4}, {"tail_df": 4.6}, {"tail_df": float("nan")},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FlowStateConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FlowStateConfig.from_dict({"model_id": "x"})
        with self.assertRaises(TypeError):
            FlowStateForecaster(config="bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FlowStateForecaster(backend="bad")  # type: ignore[arg-type]

    def test_lazy_registry_and_missing_optional_deps_raise_clear_import_error(self) -> None:
        reg = default_registry()
        self.assertIn(FLOWSTATE_MODEL_NAME, reg.names)
        spec = reg.get_spec(FLOWSTATE_MODEL_NAME)
        self.assertEqual(spec.optional_dependencies, FLOWSTATE_OPTIONAL_DEPS)
        model = reg.create(FLOWSTATE_MODEL_NAME, {"tail_df": 4.2, "context_steps": 128})
        self.assertIsInstance(model, FlowStateForecaster)
        assert isinstance(model, FlowStateForecaster)
        self.assertEqual(model.config.tail_df, 4.2)
        self.assertEqual(model.config.context_steps, 128)
        with self.assertRaises(ValueError):
            reg.create(FLOWSTATE_MODEL_NAME, {"unknown_key": 1})

        if not spec.is_available:
            pts = _dense_points(32)
            ctx = _make_context(pts)
            req = ForecastRequest(pts[-1].timestamp_utc, horizon_seconds=3600, target_quantile=0.999)
            with self.assertRaises(ImportError) as exc_info:
                model.predict(ctx, req)
            self.assertIn("pip install torch granite-tsfm", str(exc_info.exception))

    def test_backend_output_extraction_and_input_validation(self) -> None:
        arr = np.zeros((1, 9, 16, 1), dtype=np.float64)
        arr[0, :, 11, 0] = np.linspace(10.0, 18.0, 9)
        extracted = extract_flowstate_quantiles(_RawOutputBox(arr), horizon_steps=12)
        assert extracted is not None
        self.assertEqual(extracted[0], FLOWSTATE_QUANTILES)
        np.testing.assert_allclose(extracted[1], np.linspace(10.0, 18.0, 9))
        self.assertIsNone(extract_flowstate_quantiles(_RawOutputBox(arr), horizon_steps=20))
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
        with self.assertRaises(ValueError):
            backend.predict_quantiles(np.array([], dtype=np.float64), horizon_steps=12, scale_factor=0.1)
        with self.assertRaises(ValueError):
            backend.predict_quantiles(np.array([1.0, 2.0]), horizon_steps=12, scale_factor=0.0)


class FlowStateGridAndAbstentionTest(unittest.TestCase):
    def test_dense_grid_caps_at_4096_and_interpolates_brief_interior_gaps(self) -> None:
        backend = FakeFlowStateBackend()
        model = FlowStateForecaster(backend=backend, normalize_by_active_entities=False)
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
        self.assertEqual(fc.metadata_dict["interpolated_steps"], "0")

        gapped = list(_dense_points(40, base_kw=10.0))
        gapped[10] = HistoryPoint(gapped[10].timestamp_utc, None, 0)
        gapped[11] = HistoryPoint(gapped[11].timestamp_utc, None, 0)
        fc_gap = model.predict(_make_context(tuple(gapped)), ForecastRequest(gapped[-1].timestamp_utc, 3600, 0.50))
        assert fc_gap is not None
        gap_vals = backend.calls[1][0]
        self.assertAlmostEqual(gap_vals[10], 15.0, places=9)
        self.assertAlmostEqual(gap_vals[11], 15.5, places=9)
        self.assertEqual(fc_gap.metadata_dict["interpolated_steps"], "2")

    def test_trailing_staleness_shifts_horizon_without_forward_fill_and_abstains_on_violations(self) -> None:
        backend = FakeFlowStateBackend()
        model = FlowStateForecaster(
            backend=backend, normalize_by_active_entities=False,
            min_valid_steps=20, max_staleness_seconds=600, max_gap_steps=2, max_missing_fraction=0.20,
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

        big_gap = list(_dense_points(30, base_kw=20.0))
        for i in (10, 11, 12):
            big_gap[i] = HistoryPoint(big_gap[i].timestamp_utc, None, 0)
        self.assertIsNone(model.predict(_make_context(tuple(big_gap)), ForecastRequest(big_gap[-1].timestamp_utc, 3600, 0.50)))

        many_missing = [
            HistoryPoint(p.timestamp_utc, None, 0) if (i % 3 == 1 and 0 < i < 29) else p
            for i, p in enumerate(_dense_points(30, base_kw=20.0))
        ]
        self.assertIsNone(model.predict(_make_context(tuple(many_missing)), ForecastRequest(many_missing[-1].timestamp_utc, 3600, 0.50)))
        self.assertIsNone(model.predict(_make_context(_dense_points(10)), ForecastRequest(T0 + 9 * 300, 3600, 0.50)))
        self.assertIsNone(model.predict(_make_context(()), ForecastRequest(T0, 3600, 0.50)))
        none_model = FlowStateForecaster(backend=FakeFlowStateBackend(return_none=True))
        self.assertIsNone(none_model.predict(_make_context(_dense_points(30)), ForecastRequest(T0 + 29 * 300, 3600, 0.50)))


if __name__ == "__main__":
    unittest.main()
