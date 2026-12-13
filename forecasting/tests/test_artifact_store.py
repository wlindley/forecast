"""Boundary tests for `forecasting.artifact_store`."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from collections.abc import Sequence

from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import (
    CodecLookup, Forecaster, ForecasterCodec, ForecasterStore, TrainableForecaster,
    validate_fit_inputs, validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest, ArtifactProvenance, Forecast, ForecastContext,
    ForecasterSpec, ForecastRequest, HistoryPoint, HistorySpec, SeriesHistory, SeriesRef,
)

T0 = 1_764_547_200


class _FittedBiasModel(Forecaster):
    _spec = ForecasterSpec("bias_stub", "1", HistorySpec(600))

    def __init__(self, bias_kw: float) -> None:
        self.bias_kw = float(bias_kw)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            latest.load_kw + self.bias_kw, self.spec.name, self.spec.version,
        )


class _BiasCodec(ForecasterCodec):
    def __init__(self, format_version: str = "1") -> None:
        self._format_version = format_version

    @property
    def model_name(self) -> str:
        return "bias_stub"

    @property
    def model_version(self) -> str:
        return "1"

    @property
    def format_version(self) -> str:
        return self._format_version

    def serialize(self, forecaster: Forecaster) -> bytes:
        assert isinstance(forecaster, _FittedBiasModel)
        return json.dumps({"bias_kw": forecaster.bias_kw}, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Forecaster:
        del manifest
        return _FittedBiasModel(float(json.loads(payload.decode("utf-8"))["bias_kw"]))


class _SimpleCodecLookup(CodecLookup):
    def __init__(self, codec: ForecasterCodec) -> None:
        self._codecs = {(codec.model_name, codec.model_version): codec}

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        return self._codecs[(model_name, model_version)]


class _TrainableBiasModel(TrainableForecaster):
    _spec = ForecasterSpec("bias_stub", "1", HistorySpec(600))
    _train_history = HistorySpec(3600)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        vals = [p.load_kw for ctx in contexts for p in ctx.target.points if p.load_kw is not None]
        return _FittedBiasModel(max(vals) - min(vals) if vals else 0.0)


def _assert_shared_contract(test: unittest.TestCase, store: ForecasterStore) -> None:
    test.assertIsInstance(store, ForecasterStore)
    ref_a, ref_b = SeriesRef("nz_emi", "network", "VECTOR"), SeriesRef("nz_emi", "network", "ORION")
    ref_c = SeriesRef("heatpump", "fleet_total")
    ctx = ForecastContext(
        ref_a, T0, "Pacific/Auckland",
        SeriesHistory(ref_a, T0 - 300, T0, (HistoryPoint(T0 - 300, 10.0, 1), HistoryPoint(T0, 17.5, 1))),
    )
    trainer = _TrainableBiasModel()
    test.assertIsInstance(trainer, TrainableForecaster)
    fitted = trainer.fit((ctx,), horizon_seconds=3600, target_quantile=0.999)
    p1 = ArtifactProvenance("art-1", (ref_a, ref_c), T0, 3600, 0.999, T0 + 5, tags=(("env", "test"),))
    p2 = ArtifactProvenance("art-2", (ref_b,), T0 + 3600, 86400, 0.999, T0 + 3605)
    m1 = store.save(fitted, p1)
    test.assertEqual(store.get_manifest("art-1"), m1)
    with test.assertRaises(FileExistsError):
        store.save(fitted, p1, overwrite=False)
    store.save(_FittedBiasModel(9.5), p1, overwrite=True)
    req = ForecastRequest(T0, 3600, 0.999)
    test.assertEqual(store.load("art-1").forecaster.predict(ctx, req), _FittedBiasModel(9.5).predict(ctx, req))
    store.save(fitted, p2)
    test.assertEqual([m.artifact_id for m in store.list_manifests()], ["art-1", "art-2"])
    test.assertEqual([m.artifact_id for m in store.list_manifests(series=ref_a)], ["art-1"])
    test.assertEqual([m.artifact_id for m in store.list_manifests(series=ref_c)], ["art-1"])
    test.assertEqual([m.artifact_id for m in store.list_manifests(series=ref_b)], ["art-2"])
    test.assertEqual([m.artifact_id for m in store.list_manifests(horizon_seconds=86400)], ["art-2"])
    test.assertEqual([m.artifact_id for m in store.list_manifests(trained_as_of_max_utc=T0)], ["art-1"])
    store.delete("art-1")
    with test.assertRaises(KeyError):
        store.load("art-1")
    with test.assertRaises(KeyError):
        store.delete("art-1")


class ArtifactStoreContractTest(unittest.TestCase):
    def test_in_memory_and_local_stores_pass_shared_contract(self) -> None:
        mem_store = InMemoryForecasterStore(_SimpleCodecLookup(_BiasCodec()))
        _assert_shared_contract(self, mem_store)
        self.assertEqual([m.artifact_id for m in mem_store.list_manifests()], ["art-2"])
        with tempfile.TemporaryDirectory() as tmp:
            local_store = LocalForecasterStore(pathlib.Path(tmp), _SimpleCodecLookup(_BiasCodec()))
            self.assertEqual(local_store.root_dir, pathlib.Path(tmp))
            self.assertEqual(local_store.artifact_dir("art-2"), pathlib.Path(tmp) / "art-2")
            _assert_shared_contract(self, local_store)
            self.assertEqual([m.artifact_id for m in local_store.list_manifests()], ["art-2"])

    def test_local_store_tamper_format_mismatch_and_manifest_without_deserialize(self) -> None:
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            store = LocalForecasterStore(root, _SimpleCodecLookup(_BiasCodec()))
            m = store.save(_FittedBiasModel(2.0), ArtifactProvenance("chk-1", (ref,), T0, 3600, 0.999, T0))
            # Corrupt payload.bin -> get_manifest still works without deserializing, load rejects SHA-256
            (root / "chk-1" / "payload.bin").write_bytes(b'{"bias_kw": 999.0}')
            self.assertEqual(store.get_manifest("chk-1"), m)
            with self.assertRaises(ValueError):
                store.load("chk-1")
            # Format version mismatch rejected on reload
            store.save(_FittedBiasModel(2.0), ArtifactProvenance("fmt-1", (ref,), T0, 3600, 0.999, T0))
            v2_store = LocalForecasterStore(root, _SimpleCodecLookup(_BiasCodec(format_version="2")))
            with self.assertRaises(ValueError):
                v2_store.load("fmt-1")


if __name__ == "__main__":
    unittest.main()
