from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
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
    is_chronos3_available,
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



if __name__ == "__main__":
    unittest.main()
