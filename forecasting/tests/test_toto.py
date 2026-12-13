from __future__ import annotations

from contextlib import nullcontext
import json
import math
import pathlib
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import special

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore, LocalForecasterStore
from forecasting.base import Forecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.toto import (
    DEFAULT_CHECKPOINT_ID,
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    TOTO_FORMAT_VERSION,
    TOTO_MODEL_NAME,
    TOTO_MODEL_VERSION,
    LazyTotoBackend,
    TotoCodec,
    TotoConfig,
    TotoForecaster,
    extrapolate_toto_quantile,
    is_toto_available,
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.tests.fakes import FakeTotoBackend

T0 = 1_764_547_200
REF_HP = SeriesRef("heatpump", "fleet_total")
REF_NZ = SeriesRef("nz_emi", "total", "NZ")


def _build_context(
    ref: SeriesRef,
    start_utc: int,
    values: list[float | None],
    entities: list[int] | None = None,
    *,
    as_of_utc: int | None = None,
) -> ForecastContext:
    end_utc = start_utc + (len(values) - 1) * INTERVAL_SECONDS if values else start_utc
    effective_as_of = end_utc if as_of_utc is None else as_of_utc
    pts: list[HistoryPoint] = []
    for idx, val in enumerate(values):
        ts = start_utc + idx * INTERVAL_SECONDS
        if val is None:
            pts.append(HistoryPoint(ts, None, 0))
        else:
            ent = 1 if entities is None else entities[idx]
            pts.append(HistoryPoint(ts, val, ent))
    return ForecastContext(ref, effective_as_of, "UTC", SeriesHistory(ref, start_utc, effective_as_of, tuple(pts)))


def _registry_with_toto() -> ForecasterRegistry:
    reg = ForecasterRegistry()
    reg.register_codec(TotoCodec())
    return reg


class TotoConfigAndCodecTest(unittest.TestCase):
    def test_defaults_spec_and_dict_roundtrip(self) -> None:
        cfg = TotoConfig()
        model = TotoForecaster(cfg)
        self.assertIsInstance(model, Forecaster)
        self.assertEqual(model.spec.name, TOTO_MODEL_NAME)
        self.assertEqual(model.spec.version, TOTO_MODEL_VERSION)
        self.assertEqual(model.spec.history.lookback_seconds, MAX_CONTEXT_STEPS * INTERVAL_SECONDS)
        self.assertEqual(cfg.checkpoint_id, DEFAULT_CHECKPOINT_ID)
        self.assertEqual(TotoConfig.from_dict(cfg.to_dict()), cfg)
        small = TotoConfig.from_dict({
            "checkpoint_id": "Datadog/Toto-2.0-4m",
            "context_steps": 512,
            "tail_df": 3.5,
            "device": "cuda:0",
            "decode_block_size": 768,
            "normalize_by_active_entities": False,
        })
        self.assertEqual(small.checkpoint_id, "Datadog/Toto-2.0-4m")
        self.assertEqual(small.decode_block_size, 768)
        with self.assertRaises(TypeError):
            TotoForecaster("bad")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TotoForecaster(backend="bad")  # type: ignore[arg-type]

    def test_config_rejects_invalid_values_and_unknown_keys(self) -> None:
        bad_cases: list[dict[str, object]] = [
            {"checkpoint_id": ""},
            {"checkpoint_id": "Datadog/Toto 2.0"},
            {"checkpoint_id": "Datadog/Toto\n2.0"},
            {"context_steps": 1},
            {"context_steps": MAX_CONTEXT_STEPS + 1},
            {"context_steps": True},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": 150},
            {"min_valid_points": 1},
            {"context_steps": 10, "min_valid_points": 11},
            {"normalize_by_active_entities": 1},
            {"tail_df": 2.0},
            {"tail_df": 31.0},
            {"tail_df": math.nan},
            {"tail_df": math.inf},
            {"device": "tpu"},
            {"device": "cuda:abc"},
            {"decode_block_size": 0},
            {"decode_block_size": True},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TotoConfig(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TotoConfig.from_dict({"unknown_key": 1})
        with self.assertRaises(ValueError):
            TotoConfig.from_dict("not_a_mapping")  # type: ignore[arg-type]

    def test_codec_json_roundtrip_stores_and_error_guards(self) -> None:
        cfg = TotoConfig(
            checkpoint_id="Datadog/Toto-2.0-4m",
            context_steps=256,
            max_staleness_seconds=1800,
            min_valid_points=8,
            normalize_by_active_entities=False,
            tail_df=4.5,
            device="mps",
            decode_block_size=128,
        )
        model = TotoForecaster(cfg, backend=FakeTotoBackend())
        codec = TotoCodec()
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], TOTO_FORMAT_VERSION)
        self.assertEqual(parsed["config"], cfg.to_dict())

        prov = ArtifactProvenance("toto-v1", (REF_HP,), T0, 3600, 0.999, T0)
        mem_store = InMemoryForecasterStore(_registry_with_toto())
        manifest = mem_store.save(model, prov)
        loaded_mem = mem_store.load("toto-v1").forecaster
        assert isinstance(loaded_mem, TotoForecaster)
        self.assertEqual(loaded_mem.config, cfg)

        with tempfile.TemporaryDirectory() as tmp:
            disk_store = LocalForecasterStore(pathlib.Path(tmp), _registry_with_toto())
            disk_store.save(model, prov)
            loaded_disk = disk_store.load("toto-v1").forecaster
            assert isinstance(loaded_disk, TotoForecaster)
            self.assertEqual(loaded_disk.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            "toto-bad", TOTO_MODEL_NAME, TOTO_MODEL_VERSION, "2", (REF_HP,),
            T0, 3600, 0.999, HistorySpec(3600), T0, manifest.payload_sha256, manifest.payload_bytes,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_payload in (
            b"[]",
            json.dumps({"format_version": "9", "config": cfg.to_dict()}).encode("utf-8"),
            json.dumps({"format_version": TOTO_FORMAT_VERSION, "config": {"checkpoint_id": "x"}}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)



if __name__ == "__main__":
    unittest.main()
