from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
import json
import math
from types import ModuleType
import unittest
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import CodecLookup, Forecaster, ForecasterCodec
from forecasting.baselines._chronos2_runtime import (
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    Chronos2InferenceRequest,
    LazyChronos2Backend,
    build_calendar_covariates,
    coerce_quantile_matrix,
    extrapolate_quantile,
)
from forecasting.baselines.chronos2 import (
    CHRONOS2_FORMAT_VERSION,
    CHRONOS2_MODEL_NAME,
    CHRONOS2_MODEL_VERSION,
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
        self.calls.append((inputs, prediction_length, list(quantile_levels)))
        arr = np.tile(np.linspace(10.0, 30.0, len(quantile_levels), dtype=np.float64), (1, prediction_length, 1))
        return ([_TensorWrapper(arr)], np.full((1, prediction_length), 20.0, dtype=np.float64))


class Chronos2LazyImportAndRegistryTest(unittest.TestCase):
    def test_registry_discovery_and_missing_optional_deps_error(self) -> None:
        reg = default_registry()
        self.assertIn(CHRONOS2_MODEL_NAME, reg.names)
        spec = reg.get_spec(CHRONOS2_MODEL_NAME)
        self.assertEqual(spec.version, CHRONOS2_MODEL_VERSION)
        self.assertEqual(spec.optional_dependencies, ("torch", "chronos"))
        self.assertEqual(spec.history.lookback_seconds, MAX_CONTEXT_STEPS * INTERVAL_SECONDS)

        model = reg.create(CHRONOS2_MODEL_NAME, {"tail_df": 4.0, "max_staleness_seconds": 600})
        self.assertIsInstance(model, Chronos2Forecaster)
        assert isinstance(model, Chronos2Forecaster)
        self.assertEqual(model.config.tail_df, 4.0)
        self.assertEqual(model.config.max_staleness_seconds, 600)
        with self.assertRaises(ValueError):
            reg.create(CHRONOS2_MODEL_NAME, {"unknown_param": 1})

        if not reg.is_available(CHRONOS2_MODEL_NAME):
            self.assertNotIn(CHRONOS2_MODEL_NAME, reg.available_names)
            ctx = _make_context(T0, 30, lambda i, _ts: 100.0 + float(i))
            req = ForecastRequest(origin_utc=ctx.as_of_utc, horizon_seconds=3600, target_quantile=0.999)
            with self.assertRaises(ImportError) as err:
                model.predict(ctx, req)
            self.assertIn("torch", str(err.exception))
            self.assertIn("chronos-forecasting", str(err.exception))

    def test_lazy_backend_caches_pipeline_invokes_inference_mode_and_validates_output(self) -> None:
        rec = _PipelineRecord(loaded_args=[], calls=[])
        torch_mod = ModuleType("torch")

        def _enter_inference_mode() -> object:
            rec.inference_mode_entries += 1
            return nullcontext()

        setattr(torch_mod, "inference_mode", _enter_inference_mode)
        chronos_mod = ModuleType("chronos")

        @dataclass
        class _PipelineFactory:
            @staticmethod
            def from_pretrained(model_id: str, *, device_map: str) -> _PipelineRecord:
                rec.loaded_args.append((model_id, device_map))
                return rec

        setattr(chronos_mod, "Chronos2Pipeline", _PipelineFactory)
        modules = {"torch": torch_mod, "chronos": chronos_mod}

        backend = LazyChronos2Backend("amazon/chronos-2-small", "cpu", import_module=modules.__getitem__)
        self.assertEqual(backend.model_id, "amazon/chronos-2-small")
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
        self.assertEqual(rec.loaded_args, [("amazon/chronos-2-small", "cpu")])
        self.assertEqual(rec.inference_mode_entries, 2)
        self.assertIn("past_covariates", rec.calls[0][0][0])
        self.assertIn("future_covariates", rec.calls[0][0][0])
        self.assertNotIn("past_covariates", rec.calls[1][0][0])

        missing_cls_mod = ModuleType("chronos")
        bad_backend = LazyChronos2Backend(
            "amazon/chronos-2-small", "cpu", import_module={"torch": torch_mod, "chronos": missing_cls_mod}.__getitem__
        )
        with self.assertRaises(ImportError):
            bad_backend.predict_quantiles(inf_req)

        self.assertEqual(coerce_quantile_matrix(np.zeros((1, 1, 4, 3)), 4, 3).shape, (4, 3))
        with self.assertRaises(ValueError):
            coerce_quantile_matrix(np.zeros((3, 3)), 4, 3)
        bad_nan = np.zeros((4, 3))
        bad_nan[0, 0] = math.nan
        with self.assertRaises(ValueError):
            coerce_quantile_matrix(bad_nan, 4, 3)


if __name__ == "__main__":
    unittest.main()
