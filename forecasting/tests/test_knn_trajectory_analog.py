"""Boundary tests for `forecasting.baselines.knn_trajectory_analog`."""
from __future__ import annotations

import json
import math
import pathlib
import tempfile
import unittest

from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.knn_trajectory_analog import (
    KNN_ANALOG_FORMAT_VERSION,
    KNN_ANALOG_MODEL_NAME,
    KNN_ANALOG_MODEL_VERSION,
    KnnTrajectoryAnalogCodec,
    KnnTrajectoryAnalogConfig,
    KnnTrajectoryAnalogForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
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
from forecasting.registry import ForecasterRegistry

T0 = 1_764_547_200  # 2025-12-01T00:00:00Z (Monday)
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _registry_with_knn() -> ForecasterRegistry:
    reg = ForecasterRegistry()
    reg.register_codec(KnnTrajectoryAnalogCodec())
    return reg


class KnnTrajectoryAnalogConfigAndCodecTest(unittest.TestCase):
    def test_default_config_spec_and_dict_roundtrip(self) -> None:
        cfg = KnnTrajectoryAnalogConfig()
        model = KnnTrajectoryAnalogForecaster(cfg)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, KNN_ANALOG_MODEL_NAME)
        self.assertEqual(model.spec.version, KNN_ANALOG_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, 5_184_000 + 10_800 + 300)
        self.assertEqual(KnnTrajectoryAnalogConfig.from_dict(cfg.to_dict()), cfg)
        self.assertEqual(KnnTrajectoryAnalogConfig.from_dict({"k_neighbors": 25, "distance_metric": "l1"}).k_neighbors, 25)
        with self.assertRaises(TypeError):
            KnnTrajectoryAnalogForecaster("bad")  # type: ignore[arg-type]

    def test_config_rejects_invalid_values_booleans_and_unknown_keys(self) -> None:
        bad_kwargs: list[dict[str, object]] = [
            {"lookback_seconds": 0},
            {"lookback_seconds": 10_800, "window_seconds": 10_800},
            {"lookback_seconds": 450},
            {"lookback_seconds": True},
            {"window_seconds": 300},
            {"tod_window_seconds": 43_500},
            {"tod_window_seconds": -300},
            {"k_neighbors": 5, "min_neighbors": 10},
            {"min_neighbors": 2},
            {"min_neighbors": True},
            {"match_day_type": 1},
            {"normalize_by_active_entities": "yes"},
            {"distance_metric": "cosine"},
            {"diff_weight": -0.1},
            {"diff_weight": math.nan},
            {"diff_weight": math.inf},
            {"max_staleness_seconds": 150},
            {"min_valid_fraction": 0.0},
            {"min_valid_fraction": 1.1},
            {"max_interp_gap_steps": -1},
            {"tail_threshold_quantile": 0.5},
            {"tail_threshold_quantile": 0.995},
            {"tail_df": 2.0},
            {"tail_df": math.nan},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    KnnTrajectoryAnalogConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            KnnTrajectoryAnalogConfig.from_dict({"unknown_param": 1})
        with self.assertRaises(ValueError):
            KnnTrajectoryAnalogConfig.from_dict("not_a_mapping")  # type: ignore[arg-type]

    def test_codec_roundtrips_in_memory_and_local_stores_and_rejects_bad_payloads(self) -> None:
        codec = KnnTrajectoryAnalogCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        cfg = KnnTrajectoryAnalogConfig(
            lookback_seconds=86_400 * 14,
            window_seconds=3_600,
            tod_window_seconds=900,
            k_neighbors=20,
            min_neighbors=5,
            match_day_type=False,
            normalize_by_active_entities=False,
            distance_metric="l1",
            diff_weight=0.5,
            max_staleness_seconds=600,
            min_valid_fraction=0.8,
            max_interp_gap_steps=1,
            tail_threshold_quantile=0.9,
            tail_df=4.0,
        )
        model = KnnTrajectoryAnalogForecaster(cfg)
        reg = _registry_with_knn()
        mem_store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("knn-1", REF_HP, T0, 3600, 0.999, T0)
        manifest = mem_store.save(model, prov)
        reloaded = mem_store.load("knn-1").forecaster
        assert isinstance(reloaded, KnnTrajectoryAnalogForecaster)
        self.assertEqual(reloaded.config, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            disk_store = LocalForecasterStore(pathlib.Path(tmp), reg)
            disk_store.save(model, prov)
            disk_loaded = disk_store.load("knn-1").forecaster
            assert isinstance(disk_loaded, KnnTrajectoryAnalogForecaster)
            self.assertEqual(disk_loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "knn-2", KNN_ANALOG_MODEL_NAME, KNN_ANALOG_MODEL_VERSION, "2",
            REF_HP, T0, 3600, 0.999, HistorySpec(3600), T0, manifest.payload_sha256, manifest.payload_bytes,
        )
        raw = codec.serialize(model)
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_obj in (
            {"format_version": "2", "config": cfg.to_dict()},
            {"format_version": KNN_ANALOG_FORMAT_VERSION, "config": {"k_neighbors": 20}},
            ["not", "a", "dict"],
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(json.dumps(bad_obj).encode("utf-8"), manifest)

    def test_predict_rejects_lookahead_and_abstains_on_empty_or_stale_history(self) -> None:
        model = KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig(max_staleness_seconds=600))
        future_ctx = ForecastContext(REF_HP, T0 + 300, "UTC", SeriesHistory(REF_HP, T0 + 300, T0 + 300, ()))
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin_utc=T0))
        empty_ctx = ForecastContext(REF_HP, T0, "UTC", SeriesHistory(REF_HP, T0 + 300, T0, ()))
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=T0)))
        stale_ctx = ForecastContext(
            REF_HP, T0, "UTC", SeriesHistory(REF_HP, T0 - 900, T0, (HistoryPoint(T0 - 900, 10.0, 1),)),
        )
        self.assertIsNone(model.predict(stale_ctx, ForecastRequest(origin_utc=T0)))


if __name__ == "__main__":
    unittest.main()
