from __future__ import annotations

import unittest

from forecast_data.models import INTERVAL_SECONDS
from forecasting.base import (
    CodecLookup,
    ContextLoader,
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    ForecasterStore,
    LoadedForecaster,
    TrainableForecaster,
    TrainableForecasterRegistration,
    history_window_bounds,
    validate_can_predict_args,
    validate_fit_inputs,
    validate_param_keys,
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
from forecasting.tests.fakes import DummyForecaster, DummyTrainableForecaster

T0 = 1_764_547_200


class _DuckTypedNotForecaster:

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
        fc = DummyForecaster()
        tr = DummyTrainableForecaster()
        self.assertIsInstance(fc, Forecaster)
        self.assertNotIsInstance(fc, TrainableForecaster)
        self.assertIsInstance(tr, TrainableForecaster)
        self.assertNotIsInstance(tr, Forecaster)
        self.assertEqual(fc.can_predict(3600), (True, None))
        self.assertEqual(fc.can_predict(604800, available_history_seconds=0), (True, None))
        self.assertEqual(tr.can_predict(2592000, available_history_seconds=86400), (True, None))
        self.assertEqual(validate_can_predict_args(3600), (3600, None))
        self.assertEqual(validate_can_predict_args(3600, available_history_seconds=0), (3600, 0))
        for bad_h in (0, -300, 150):
            with self.assertRaises(ValueError):
                fc.can_predict(bad_h)
            with self.assertRaises(ValueError):
                tr.can_predict(bad_h)
        for bad_hist in (-300, 150):
            with self.assertRaises(ValueError):
                fc.can_predict(3600, available_history_seconds=bad_hist)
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

        ref_b = SeriesRef("heatpump", "fleet_total")
        ctx_b = ForecastContext(ref_b, T0, "America/Los_Angeles", SeriesHistory(ref_b, T0, T0, (HistoryPoint(T0, 5.0, 1),)))
        self.assertEqual(validate_fit_inputs((ctx,), horizon_seconds=3600, target_quantile=0.999), (ctx,))
        self.assertEqual(validate_fit_inputs([ctx, ctx_b], horizon_seconds=3600, target_quantile=0.999), (ctx, ctx_b))
        for bad_seq in (ctx, "bad", (ctx, "bad")):
            with self.assertRaises(TypeError):
                validate_fit_inputs(bad_seq, horizon_seconds=3600)  # type: ignore[arg-type]
        ctx_late = ForecastContext(ref_b, T0 + 300, "America/Los_Angeles", SeriesHistory(ref_b, T0 + 300, T0 + 300, ()))
        for bad_val in ((), (ctx, ctx), (ctx, ctx_late)):
            with self.assertRaises(ValueError):
                validate_fit_inputs(bad_val, horizon_seconds=3600)
        for kwargs in [dict(horizon_seconds=0), dict(horizon_seconds=150), dict(horizon_seconds=3600, target_quantile=1.0)]:
            with self.assertRaises(ValueError):
                validate_fit_inputs((ctx,), **kwargs)  # type: ignore[arg-type]

        manifest = ArtifactManifest("m1", "dummy", "1", "1", (ref,), T0, 3600, 0.999, HistorySpec(300), T0, "0" * 64, 2)
        loaded = LoadedForecaster(DummyForecaster(), manifest)
        self.assertEqual(loaded.manifest, manifest)
        with self.assertRaises(TypeError):
            LoadedForecaster(DummyTrainableForecaster(), manifest)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LoadedForecaster(DummyForecaster(), "bad")  # type: ignore[arg-type]

    def test_registration_descriptors_and_validate_param_keys(self) -> None:
        from forecasting.baselines.persistence import PersistenceCodec

        spec = ForecasterSpec("dummy", "1", HistorySpec(300))
        codec = PersistenceCodec()
        direct = DirectForecasterRegistration(spec=spec, factory=lambda _p: DummyForecaster(), codecs=(codec,))
        self.assertEqual(direct.spec, spec)
        self.assertEqual(direct.codecs, (codec,))
        trainable = TrainableForecasterRegistration(spec=spec, factory=lambda _p: DummyTrainableForecaster())
        self.assertEqual(trainable.spec, spec)
        self.assertEqual(trainable.codecs, ())

        for reg_cls, good_factory in (
            (DirectForecasterRegistration, lambda _p: DummyForecaster()),
            (TrainableForecasterRegistration, lambda _p: DummyTrainableForecaster()),
        ):
            with self.assertRaises(TypeError):
                reg_cls(spec="bad", factory=good_factory)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                reg_cls(spec=spec, factory="not_callable")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                reg_cls(spec=spec, factory=good_factory, codecs=[codec])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                reg_cls(spec=spec, factory=good_factory, codecs=("bad",))  # type: ignore[arg-type]

        validate_param_keys({}, frozenset({"a", "b"}), "dummy")
        validate_param_keys({"a": 1}, frozenset({"a", "b"}), "dummy")
        with self.assertRaises(ValueError):
            validate_param_keys({"a": 1, "c": 2}, frozenset({"a", "b"}), "dummy")
        with self.assertRaises(TypeError):
            validate_param_keys(["a"], frozenset({"a"}), "dummy")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
