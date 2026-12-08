"""Boundary tests for `forecasting.base` ABCs, window math, and guards."""
from __future__ import annotations

import unittest

from forecast_data.models import INTERVAL_SECONDS
from forecasting.base import (
    CodecLookup,
    ContextLoader,
    Forecaster,
    ForecasterCodec,
    ForecasterStore,
    LoadedForecaster,
    TrainableForecaster,
    history_window_bounds,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)

T0 = 1_764_547_200


class _DummyForecaster(Forecaster):
    @property
    def spec(self) -> ForecasterSpec:
        return ForecasterSpec("dummy", "1", HistorySpec(300))

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None


class _DummyTrainable(TrainableForecaster):
    @property
    def spec(self) -> ForecasterSpec:
        return ForecasterSpec("trainable_dummy", "1", HistorySpec(300))

    @property
    def train_history(self) -> HistorySpec:
        return HistorySpec(3600)

    def fit(
        self, training_context: ForecastContext, *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        validate_fit_inputs(training_context, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        return _DummyForecaster()


class _DuckTypedNotForecaster:
    """Has matching methods without inheriting from `Forecaster`."""

    @property
    def spec(self) -> ForecasterSpec:
        return ForecasterSpec("duck", "1", HistorySpec(300))

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        del context, request
        return None


class _IncompleteForecaster(Forecaster):
    @property
    def spec(self) -> ForecasterSpec:
        return ForecasterSpec("incomplete", "1", HistorySpec(300))


class BaseAbcsAndGuardsTest(unittest.TestCase):
    def test_forecaster_and_trainable_abcs_are_distinct_and_nominal(self) -> None:
        fc = _DummyForecaster()
        tr = _DummyTrainable()
        self.assertIsInstance(fc, Forecaster)
        self.assertNotIsInstance(fc, TrainableForecaster)
        self.assertIsInstance(tr, TrainableForecaster)
        self.assertNotIsInstance(tr, Forecaster)
        # Nominal ABCs reject duck-typed non-subclasses and incomplete subclasses.
        self.assertNotIsInstance(_DuckTypedNotForecaster(), Forecaster)
        with self.assertRaises(TypeError):
            _IncompleteForecaster()  # type: ignore[abstract]
        for abc_cls in (Forecaster, TrainableForecaster, ContextLoader, ForecasterCodec, CodecLookup, ForecasterStore):
            self.assertNotIsInstance(object(), abc_cls)
            with self.assertRaises(TypeError):
                abc_cls()  # type: ignore[abstract]

    def test_history_window_bounds_semantics(self) -> None:
        self.assertEqual(history_window_bounds(T0, 0), (T0 + INTERVAL_SECONDS, T0 + INTERVAL_SECONDS))
        self.assertEqual(history_window_bounds(T0, 300), (T0, T0 + INTERVAL_SECONDS))
        self.assertEqual(history_window_bounds(T0, 3600), (T0 - 3300, T0 + INTERVAL_SECONDS))
        self.assertEqual(history_window_bounds(300, 3600), (0, 600))
        with self.assertRaises(ValueError):
            history_window_bounds(T0 + 1, 300)
        with self.assertRaises(ValueError):
            history_window_bounds(T0, -300)

    def test_validate_predict_and_fit_inputs_and_loaded_forecaster(self) -> None:
        ref = SeriesRef("nz_emi", "entity", "OTA2201")
        ctx = ForecastContext(ref, T0, "UTC", SeriesHistory(ref, T0, T0, (HistoryPoint(T0, 10.0, 1),)))
        validate_predict_inputs(ctx, ForecastRequest(T0))
        validate_predict_inputs(ctx, ForecastRequest(T0 + 300))
        with self.assertRaises(ValueError):
            validate_predict_inputs(ctx, ForecastRequest(T0 - 300))
        with self.assertRaises(TypeError):
            validate_predict_inputs("bad", ForecastRequest(T0))  # type: ignore[arg-type]

        validate_fit_inputs(ctx, horizon_seconds=3600, target_quantile=0.999)
        for kwargs in [dict(horizon_seconds=0), dict(horizon_seconds=150), dict(horizon_seconds=3600, target_quantile=1.0)]:
            with self.assertRaises(ValueError):
                validate_fit_inputs(ctx, **kwargs)  # type: ignore[arg-type]

        manifest = ArtifactManifest("m1", "dummy", "1", "1", ref, T0, 3600, 0.999, HistorySpec(300), T0, "0" * 64, 2)
        loaded = LoadedForecaster(_DummyForecaster(), manifest)
        self.assertEqual(loaded.manifest, manifest)
        with self.assertRaises(TypeError):
            LoadedForecaster(_DummyTrainable(), manifest)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LoadedForecaster(_DummyForecaster(), "bad")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
