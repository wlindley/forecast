"""Boundary tests for `forecasting.artifact_store`."""
from __future__ import annotations

import json
import unittest

from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec, ForecasterStore, validate_predict_inputs
from forecasting.models import (
    ArtifactManifest, ArtifactProvenance, Forecast, ForecastContext,
    ForecasterSpec, ForecastRequest, HistoryPoint, HistorySpec, SeriesHistory, SeriesRef,
)

T0 = 1_764_547_200


class _FittedBiasModel:
    spec = ForecasterSpec("bias_stub", "1", HistorySpec(600))

    def __init__(self, bias_kw: float) -> None:
        self.bias_kw = float(bias_kw)

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            latest.load_kw + self.bias_kw, self.spec.name, self.spec.version,
        )


class _BiasCodec:
    model_name = "bias_stub"
    model_version = "1"

    def __init__(self, format_version: str = "1") -> None:
        self.format_version = format_version

    def serialize(self, forecaster: Forecaster) -> bytes:
        assert isinstance(forecaster, _FittedBiasModel)
        return json.dumps({"bias_kw": forecaster.bias_kw}, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Forecaster:
        del manifest
        return _FittedBiasModel(float(json.loads(payload.decode("utf-8"))["bias_kw"]))


class _SimpleCodecLookup:
    def __init__(self, codec: ForecasterCodec) -> None:
        self._codecs = {(codec.model_name, codec.model_version): codec}

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        return self._codecs[(model_name, model_version)]


class InMemoryArtifactStoreTest(unittest.TestCase):
    def test_in_memory_roundtrip_overwrite_delete(self) -> None:
        store = InMemoryForecasterStore(_SimpleCodecLookup(_BiasCodec()))
        self.assertIsInstance(store, ForecasterStore)
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        ctx = ForecastContext(ref, T0, "Pacific/Auckland", SeriesHistory(ref, T0, T0, (HistoryPoint(T0, 10.0, 1),)))
        prov = ArtifactProvenance("art-1", ref, T0, 3600, 0.999, T0 + 5)
        m1 = store.save(_FittedBiasModel(3.5), prov)
        self.assertEqual(store.get_manifest("art-1"), m1)
        with self.assertRaises(FileExistsError):
            store.save(_FittedBiasModel(3.5), prov, overwrite=False)
        store.save(_FittedBiasModel(9.5), prov, overwrite=True)
        loaded = store.load("art-1")
        self.assertEqual(loaded.forecaster.predict(ctx, ForecastRequest(T0)).predicted_kw, 19.5)  # type: ignore[union-attr]
        store.delete("art-1")
        with self.assertRaises(KeyError):
            store.load("art-1")


if __name__ == "__main__":
    unittest.main()
