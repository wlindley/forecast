"""Boundary tests for `forecasting.registry` (`ForecasterRegistry` and `default_registry`)."""
from __future__ import annotations

import pathlib
import tempfile
import unittest

import forecasting
from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import CodecLookup, Forecaster, TrainableForecaster
from forecasting.baselines.diurnal_ratio import DiurnalRatioForecaster
from forecasting.baselines.knn_trajectory_analog import KnnTrajectoryAnalogForecaster
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import PersistenceResidualQuantileForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalForecaster
from forecasting.baselines.seasonal_quantile import SeasonalQuantileForecaster
from forecasting.models import ArtifactProvenance, ForecasterSpec, HistorySpec, SeriesRef
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.tests.fakes import DummyTrainableForecaster

T0 = 1_764_547_200


def _make_stub_trainable(_params: object) -> TrainableForecaster:
    return DummyTrainableForecaster(name="stub_trainable")


def _make_persistence(_params: object) -> Forecaster:
    return PersistenceForecaster()


class ForecasterRegistryTest(unittest.TestCase):
    def test_default_registry_creates_baselines_and_resolves_codecs(self) -> None:
        reg = default_registry()
        self.assertIsInstance(reg, CodecLookup)
        self.assertEqual(
            reg.names,
            (
                "persistence",
                "persistence_residual_quantile",
                "seasonal_quantile",
                "ramp_blended_seasonal",
                "diurnal_ratio",
                "knn_trajectory_analog",
            ),
        )
        self.assertEqual(reg.trainable_names, ())
        self.assertEqual(
            reg.codec_keys,
            (
                ("persistence", "1"),
                ("persistence_residual_quantile", "1"),
                ("seasonal_quantile", "1"),
                ("ramp_blended_seasonal", "1"),
                ("diurnal_ratio", "1"),
                ("knn_trajectory_analog", "1"),
            ),
        )
        self.assertEqual(reg.get_spec("persistence").name, "persistence")
        self.assertEqual(reg.get_spec("persistence_residual_quantile").name, "persistence_residual_quantile")
        self.assertEqual(reg.get_spec("seasonal_quantile").name, "seasonal_quantile")
        self.assertEqual(reg.get_spec("ramp_blended_seasonal").name, "ramp_blended_seasonal")
        self.assertEqual(reg.get_spec("diurnal_ratio").name, "diurnal_ratio")
        self.assertEqual(reg.get_spec("knn_trajectory_analog").name, "knn_trajectory_analog")

        model = reg.create("persistence", {"max_staleness_seconds": 600})
        self.assertIsInstance(model, PersistenceForecaster)
        assert isinstance(model, PersistenceForecaster)
        self.assertEqual(model.max_staleness_seconds, 600)
        with self.assertRaises(ValueError):
            reg.create("persistence", {"unknown_param": 1})

        prq = reg.create("persistence_residual_quantile", {"tod_window_seconds": 900, "min_samples": 3})
        self.assertIsInstance(prq, PersistenceResidualQuantileForecaster)
        assert isinstance(prq, PersistenceResidualQuantileForecaster)
        self.assertEqual(prq.tod_window_seconds, 900)
        self.assertEqual(prq.min_samples, 3)
        with self.assertRaises(ValueError):
            reg.create("persistence_residual_quantile", {"unknown_param": 1})

        sq = reg.create("seasonal_quantile", {"slot_window": 2, "half_life_days": None})
        self.assertIsInstance(sq, SeasonalQuantileForecaster)
        assert isinstance(sq, SeasonalQuantileForecaster)
        self.assertEqual(sq.slot_window, 2)
        self.assertIsNone(sq.half_life_days)
        with self.assertRaises(ValueError):
            reg.create("seasonal_quantile", {"unknown_param": 1})

        ramp = reg.create("ramp_blended_seasonal", {"phi": 0.75, "max_staleness_seconds": 900})
        self.assertIsInstance(ramp, RampBlendedSeasonalForecaster)
        assert isinstance(ramp, RampBlendedSeasonalForecaster)
        self.assertEqual(ramp.params_dict()["phi"], 0.75)
        with self.assertRaises(ValueError):
            reg.create("ramp_blended_seasonal", {"unknown_param": 1})

        diurnal = reg.create("diurnal_ratio", {"max_staleness_seconds": 900, "normalize_by_active_entities": False})
        self.assertIsInstance(diurnal, DiurnalRatioForecaster)
        assert isinstance(diurnal, DiurnalRatioForecaster)
        self.assertEqual(diurnal.config.max_staleness_seconds, 900)
        self.assertFalse(diurnal.config.normalize_by_active_entities)
        with self.assertRaises(ValueError):
            reg.create("diurnal_ratio", {"unknown_param": 1})

        knn = reg.create("knn_trajectory_analog", {"k_neighbors": 30, "distance_metric": "l1"})
        self.assertIsInstance(knn, KnnTrajectoryAnalogForecaster)
        assert isinstance(knn, KnnTrajectoryAnalogForecaster)
        self.assertEqual(knn.config.k_neighbors, 30)
        self.assertEqual(knn.config.distance_metric, "l1")
        with self.assertRaises(ValueError):
            reg.create("knn_trajectory_analog", {"unknown_param": 1})

        # Registry directly satisfies CodecLookup for ForecasterStore!
        store = InMemoryForecasterStore(reg)
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        store.save(model, ArtifactProvenance("reg-1", (ref,), T0, 3600, 0.999, T0))
        reloaded = store.load("reg-1").forecaster
        assert isinstance(reloaded, PersistenceForecaster)
        self.assertEqual(reloaded.max_staleness_seconds, 600)
        store.save(prq, ArtifactProvenance("reg-2", (ref,), T0, 3600, 0.999, T0))
        reloaded_prq = store.load("reg-2").forecaster
        assert isinstance(reloaded_prq, PersistenceResidualQuantileForecaster)
        self.assertEqual(reloaded_prq.tod_window_seconds, 900)
        store.save(sq, ArtifactProvenance("reg-sq-1", (ref,), T0, 3600, 0.999, T0))
        reloaded_sq = store.load("reg-sq-1").forecaster
        assert isinstance(reloaded_sq, SeasonalQuantileForecaster)
        self.assertEqual(reloaded_sq.slot_window, 2)
        self.assertIsNone(reloaded_sq.half_life_days)
        store.save(diurnal, ArtifactProvenance("reg-dr-1", (ref,), T0, 3600, 0.999, T0))
        reloaded_dr = store.load("reg-dr-1").forecaster
        assert isinstance(reloaded_dr, DiurnalRatioForecaster)
        self.assertEqual(reloaded_dr.config, diurnal.config)

        store.save(ramp, ArtifactProvenance("reg-ramp-1", (ref,), T0, 3600, 0.999, T0))
        reloaded_ramp = store.load("reg-ramp-1").forecaster
        assert isinstance(reloaded_ramp, RampBlendedSeasonalForecaster)
        self.assertEqual(reloaded_ramp.params_dict(), ramp.params_dict())

        store.save(knn, ArtifactProvenance("reg-knn-1", (ref,), T0, 3600, 0.999, T0))
        reloaded_knn = store.load("reg-knn-1").forecaster
        assert isinstance(reloaded_knn, KnnTrajectoryAnalogForecaster)
        self.assertEqual(reloaded_knn.config, knn.config)

    def test_separate_direct_and_trainable_namespaces_and_strict_return_checks(self) -> None:
        reg = ForecasterRegistry()
        spec = ForecasterSpec("stub_trainable", "1", HistorySpec(300))
        reg.register_trainable(spec, _make_stub_trainable)
        self.assertEqual(reg.trainable_names, ("stub_trainable",))
        self.assertEqual(reg.trainable_specs, (spec,))
        self.assertEqual(reg.get_trainable_spec("stub_trainable"), spec)
        tr = reg.create_trainable("stub_trainable")
        self.assertIsInstance(tr, TrainableForecaster)
        self.assertNotIsInstance(tr, Forecaster)

        with self.assertRaises(ValueError):
            reg.register_trainable(spec, _make_stub_trainable)
        with self.assertRaises(KeyError):
            reg.create("stub_trainable")
        with self.assertRaises(KeyError):
            reg.create_trainable("missing")
        with self.assertRaises(KeyError):
            reg.get_codec("missing", "1")

        reg.register(ForecasterSpec("bad_direct", "1", HistorySpec(300)), _make_stub_trainable)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            reg.create("bad_direct")
        reg.register_trainable(ForecasterSpec("bad_trainable", "1", HistorySpec(300)), _make_persistence)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            reg.create_trainable("bad_trainable")
        codec = PersistenceCodec()
        reg.register_codec(codec)
        with self.assertRaises(ValueError):
            reg.register_codec(codec)

    def test_public_exports_and_end_to_end_loader_predict_persist(self) -> None:
        for symbol in forecasting.__all__:
            self.assertTrue(hasattr(forecasting, symbol), symbol)
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        loader = forecasting.InMemoryContextLoader((
            forecasting.InMemorySeriesData(
                ref, "Pacific/Auckland",
                points=(forecasting.HistoryPoint(T0, 123.0, 2), forecasting.HistoryPoint(T0 + 300, None, 0)),
            ),
        ))
        reg = forecasting.default_registry()
        model = reg.create("persistence")
        ctx = loader.load_context(ref, as_of_utc=T0 + 300, history_spec=model.spec.history)
        req = forecasting.ForecastRequest(origin_utc=T0 + 300, horizon_seconds=3600)
        fc1 = model.predict(ctx, req)
        assert fc1 is not None and fc1.predicted_kw == 123.0
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalForecasterStore(pathlib.Path(tmp), reg)
            store.save(model, ArtifactProvenance("e2e-1", (ref,), T0 + 300, 3600, 0.999, T0 + 301))
            fc2 = store.load("e2e-1").forecaster.predict(ctx, req)
        self.assertEqual(fc2, fc1)


if __name__ == "__main__":
    unittest.main()
