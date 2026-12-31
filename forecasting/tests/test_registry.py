from __future__ import annotations

import importlib
import pathlib
import sys
import tempfile
from types import ModuleType
import unittest

import forecasting
from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import CodecLookup, Forecaster, TrainableForecaster
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.models import ArtifactProvenance, ForecasterSpec, HistorySpec, SeriesRef
from forecasting.registry import (
    ForecasterRegistry,
    _apply_registration,
    default_registry,
    discover_registrations,
)
from forecasting.tests.fakes import DummyTrainableForecaster

T0 = 1_764_547_200


def _make_stub_trainable(_params: object) -> TrainableForecaster:
    return DummyTrainableForecaster(name="stub_trainable")


def _make_persistence(_params: object) -> Forecaster:
    return PersistenceForecaster()


def _load_temp_package(tmp_root: pathlib.Path, pkg_name: str, files: dict[str, str]) -> ModuleType:
    pkg_dir = tmp_root / pkg_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        (pkg_dir / rel).write_text(content, encoding="utf-8")
    importlib.invalidate_caches()
    return importlib.import_module(pkg_name)


class ForecasterRegistryTest(unittest.TestCase):
    def test_default_registry_contract_for_all_discovered_models(self) -> None:
        reg = default_registry()
        self.assertIsInstance(reg, CodecLookup)
        self.assertGreaterEqual(len(reg.names), 1)
        self.assertEqual(reg.names, tuple(sorted(reg.names)))
        self.assertIn("persistence", reg.names)

        store = InMemoryForecasterStore(reg)
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        for idx, name in enumerate(reg.names):
            with self.subTest(model=name):
                spec = reg.get_spec(name)
                self.assertEqual(spec.name, name)
                model = reg.create(name)
                self.assertIsInstance(model, Forecaster)
                self.assertEqual(model.spec.name, name)
                with self.assertRaises(ValueError):
                    reg.create(name, {"__unknown_param__": 1})
                codec = reg.get_codec(spec.name, spec.version)
                self.assertEqual((codec.model_name, codec.model_version), (spec.name, spec.version))
                art_id = f"contract-{idx}"
                store.save(model, ArtifactProvenance(art_id, (ref,), T0, 3600, 0.999, T0))
                reloaded = store.load(art_id).forecaster
                self.assertEqual(reloaded.spec.name, name)
                self.assertEqual(reloaded.spec.version, spec.version)

    def test_discover_registrations_single_multi_private_skip_and_errors(self) -> None:
        with self.assertRaises(TypeError):
            discover_registrations(ModuleType("not_a_package"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            sys.path.insert(0, str(tmp_path))
            loaded_prefixes: list[str] = []
            try:
                ok_pkg = "_tmp_disc_ok"
                loaded_prefixes.append(ok_pkg)
                pkg = _load_temp_package(tmp_path, ok_pkg, {
                    "_helper.py": "VALUE = 123\n",
                    "alpha_direct.py": (
                        "from forecasting.base import DirectForecasterRegistration\n"
                        "from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster\n"
                        "REGISTRATION = DirectForecasterRegistration(\n"
                        "    spec=PersistenceForecaster().spec,\n"
                        "    factory=lambda _p: PersistenceForecaster(),\n"
                        "    codecs=(PersistenceCodec(),),\n"
                        ")\n"
                    ),
                    "beta_trainable.py": (
                        "from forecasting.base import TrainableForecasterRegistration\n"
                        "from forecasting.tests.fakes import DummyTrainableForecaster\n"
                        "REGISTRATIONS = (\n"
                        "    TrainableForecasterRegistration(\n"
                        "        spec=DummyTrainableForecaster(name='beta_tr').spec,\n"
                        "        factory=lambda _p: DummyTrainableForecaster(name='beta_tr'),\n"
                        "    ),\n"
                        ")\n"
                    ),
                })
                regs = discover_registrations(pkg)
                self.assertEqual([r.spec.name for r in regs], ["persistence", "beta_tr"])
                registry = ForecasterRegistry()
                for item in regs:
                    _apply_registration(registry, item)
                self.assertEqual(registry.names, ("persistence",))
                self.assertEqual(registry.trainable_names, ("beta_tr",))
                self.assertEqual(registry.codec_keys, (("persistence", "1"),))

                bad_cases: list[tuple[str, str, type[Exception]]] = [
                    ("_tmp_disc_missing", "X = 1\n", ValueError),
                    ("_tmp_disc_both", "REGISTRATION = 1\nREGISTRATIONS = (1,)\n", ValueError),
                    ("_tmp_disc_empty", "REGISTRATIONS = ()\n", TypeError),
                    ("_tmp_disc_badtype", "REGISTRATION = object()\n", TypeError),
                ]
                for pkg_name, src, exc_type in bad_cases:
                    loaded_prefixes.append(pkg_name)
                    bad_pkg = _load_temp_package(tmp_path, pkg_name, {"mod.py": src})
                    with self.subTest(pkg=pkg_name), self.assertRaises(exc_type):
                        discover_registrations(bad_pkg)
            finally:
                sys.path.remove(str(tmp_path))
                for name in list(sys.modules):
                    if any(name == p or name.startswith(f"{p}.") for p in loaded_prefixes):
                        del sys.modules[name]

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

    def test_compute_tier_assignments_and_ensemble_propagation(self) -> None:
        reg = default_registry()
        expected_heavy = {"chronos2_small", "chronos3_tiny", "timestral_28m", "toto_2_22m"}
        actual_heavy = {s.name for s in reg.specs if s.compute_tier is forecasting.ComputeTier.HEAVY}
        self.assertEqual(actual_heavy, expected_heavy)
        for spec in reg.specs:
            if spec.name not in expected_heavy:
                self.assertIs(spec.compute_tier, forecasting.ComputeTier.FAST, spec.name)

        from forecasting.baselines.pinball_hedge_ensemble import PinballHedgeEnsembleForecaster
        fast_ens = PinballHedgeEnsembleForecaster(
            members=("persistence",), member_forecasters=(reg.create("persistence"),)
        )
        self.assertIs(fast_ens.spec.compute_tier, forecasting.ComputeTier.FAST)
        heavy_ens = PinballHedgeEnsembleForecaster(
            members=("persistence", "toto_2_22m"),
            member_forecasters=(reg.create("persistence"), reg.create("toto_2_22m")),
        )
        self.assertIs(heavy_ens.spec.compute_tier, forecasting.ComputeTier.HEAVY)

    def test_default_registry_selective_model_names_and_fallback(self) -> None:
        empty = default_registry(model_names=())
        self.assertEqual((empty.names, empty.trainable_names), ((), ()))
        fast = default_registry(model_names=("persistence", "knn_trajectory_analog"))
        self.assertEqual(set(fast.names), {"persistence", "knn_trajectory_analog"})
        self.assertNotIn("chronos2_small", fast.names)
        self.assertIsInstance(fast.create("knn_trajectory_analog"), Forecaster)
        fallback = default_registry(model_names=("chronos2_small",))
        self.assertIn("chronos2_small", fallback.names)


if __name__ == "__main__":
    unittest.main()
