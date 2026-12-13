"""Boundary tests for `forecasting.baselines.persistence`."""
from __future__ import annotations

import unittest

from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import CodecLookup, Forecaster, ForecasterCodec
from forecasting.baselines.persistence import PersistenceCodec, PersistenceForecaster
from forecasting.models import (
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    SeriesHistory,
    SeriesRef,
)

T0 = 1_764_547_200


class _SingleCodecLookup(CodecLookup):
    def __init__(self, codec: ForecasterCodec) -> None:
        self._codec = codec

    def get_codec(self, model_name: str, model_version: str) -> ForecasterCodec:
        assert (model_name, model_version) == (self._codec.model_name, self._codec.model_version)
        return self._codec


class PersistenceForecasterTest(unittest.TestCase):
    def test_exact_match_negative_load_and_arbitrary_horizon_quantile(self) -> None:
        model = PersistenceForecaster(max_staleness_seconds=0)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.history.lookback_seconds, 300)
        ref = SeriesRef("nz_emi", "entity", "OTA2201")
        ctx = ForecastContext(ref, T0, "Pacific/Auckland", SeriesHistory(ref, T0, T0, (HistoryPoint(T0, -14.5, 1),)))
        fc = model.predict(ctx, ForecastRequest(origin_utc=T0, horizon_seconds=86400, target_quantile=0.99))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, -14.5)
        self.assertEqual(fc.target_utc, T0 + 86400)
        self.assertEqual(fc.target_quantile, 0.99)
        self.assertEqual(fc.metadata_dict, {"source_timestamp_utc": str(T0), "staleness_seconds": "0"})

    def test_survives_partial_missingness_up_to_staleness_bound_and_abstains_beyond(self) -> None:
        model = PersistenceForecaster(max_staleness_seconds=600)
        self.assertEqual(model.spec.history.lookback_seconds, 900)
        ref = SeriesRef("heatpump", "fleet_total")
        # Latest valid is exactly 600s stale (at boundary) followed by missing ticks -> still predicts!
        pts = (HistoryPoint(T0 - 600, 0.0, 3), HistoryPoint(T0 - 300, None, 0), HistoryPoint(T0, None, 0))
        ctx = ForecastContext(ref, T0, "Europe/London", SeriesHistory(ref, T0 - 600, T0, pts))
        fc = model.predict(ctx, ForecastRequest(origin_utc=T0, horizon_seconds=3600))
        assert fc is not None
        self.assertEqual(fc.predicted_kw, 0.0)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")

        # Exceeds max_staleness_seconds -> abstains (None)
        too_stale = ForecastContext(ref, T0, "Europe/London", SeriesHistory(ref, T0 - 900, T0, (HistoryPoint(T0 - 900, 5.0, 1),)))
        self.assertIsNone(model.predict(too_stale, ForecastRequest(origin_utc=T0)))
        # All missing or empty history -> abstains (None)
        empty = ForecastContext(ref, T0, "Europe/London", SeriesHistory(ref, T0 + 300, T0, ()))
        self.assertIsNone(model.predict(empty, ForecastRequest(origin_utc=T0)))
        all_missing = ForecastContext(ref, T0, "Europe/London", SeriesHistory(ref, T0, T0, (HistoryPoint(T0, None, 0),)))
        self.assertIsNone(model.predict(all_missing, ForecastRequest(origin_utc=T0)))

    def test_rejects_lookahead_and_bad_params_and_codec_roundtrips(self) -> None:
        for bad in (-300, 150, True):
            with self.assertRaises(ValueError):
                PersistenceForecaster(max_staleness_seconds=bad)
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        model = PersistenceForecaster(max_staleness_seconds=900)
        future_ctx = ForecastContext(ref, T0 + 300, "UTC", SeriesHistory(ref, T0 + 300, T0 + 300, ()))
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=T0))

        codec = PersistenceCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        store = InMemoryForecasterStore(_SingleCodecLookup(codec))
        store.save(model, ArtifactProvenance("pers-1", (ref,), T0, 3600, 0.999, T0))
        loaded = store.load("pers-1").forecaster
        assert isinstance(loaded, PersistenceForecaster)
        self.assertEqual(loaded.max_staleness_seconds, 900)

        from forecasting.registry import default_registry
        reg_model = default_registry().create("persistence", {"max_staleness_seconds": 600})
        assert isinstance(reg_model, PersistenceForecaster)
        self.assertEqual(reg_model.max_staleness_seconds, 600)


if __name__ == "__main__":
    unittest.main()
