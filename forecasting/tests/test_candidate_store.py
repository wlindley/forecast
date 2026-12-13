"""Boundary unit tests for `forecasting.candidate_store`."""
from __future__ import annotations

import subprocess
import unittest

from forecasting.boundaries.candidates import CandidateRecord, CandidateRegistry, CandidateSeriesScore
from forecasting.candidate_store import GcsCandidateRegistryStore, InMemoryCandidateRegistryStore
from forecasting.tests.fakes import FakeObjectStore

_BUCKET = "gs://test-bucket/backtest-artifacts"
_START = 1_762_000_200
_END = _START + 86_400


def _sample_registry() -> CandidateRegistry:
    rec = CandidateRecord(
        forecaster_id="persistence@1",
        model_name="persistence",
        model_version="1",
        params=(),
        artifact_id=None,
        artifact_gcs_uri=None,
        horizon_seconds=3600,
        target_quantile=0.999,
        run_id="run-1",
        run_mode="verify",
        spec_sha256="b" * 64,
        subset_start_utc=_START,
        subset_end_utc=_END,
        evaluated_at_utc=_END + 300,
        series_scores=(
            CandidateSeriesScore("heatpump/fleet_total", 300, 300, 0.25, 0.0),
            CandidateSeriesScore("nz_emi/total/NZ", 300, 300, 0.15, 0.0),
        ),
    )
    return CandidateRegistry(updated_at_utc=_END + 300, candidates=(rec,))


class CandidateStoreTest(unittest.TestCase):
    def test_in_memory_store_round_trip_and_type_checks(self) -> None:
        store = InMemoryCandidateRegistryStore()
        self.assertIsNone(store.load())
        reg = _sample_registry()
        uri = store.save(reg)
        self.assertTrue(uri.endswith("candidates.json"))
        self.assertEqual(store.load(), reg)
        with self.assertRaises(TypeError):
            store.save("not-a-registry")  # type: ignore[arg-type]

    def test_gcs_store_empty_round_trip_corrupt_and_transport_error(self) -> None:
        obj = FakeObjectStore()
        store = GcsCandidateRegistryStore(obj, f"{_BUCKET}/")
        self.assertEqual(store.artifact_bucket_uri, _BUCKET)
        self.assertEqual(store.registry_uri, f"{_BUCKET}/candidates.json")
        self.assertIsNone(store.load())

        reg = _sample_registry()
        saved_uri = store.save(reg)
        self.assertEqual(saved_uri, f"{_BUCKET}/candidates.json")
        self.assertIn(saved_uri, obj.objects)
        self.assertEqual(store.load(), reg)

        # Corrupt JSON fails closed with ValueError.
        obj.objects[saved_uri] = b"{corrupt"
        with self.assertRaises(ValueError):
            store.load()

        # Non-empty transport error propagates cleanly.
        obj.fail_ls = subprocess.CalledProcessError(1, ["gcloud"], stderr="permission denied")
        with self.assertRaises(subprocess.CalledProcessError):
            store.load()

    def test_gcs_store_rejects_invalid_constructor_args(self) -> None:
        with self.assertRaises(TypeError):
            GcsCandidateRegistryStore("bad", _BUCKET)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            GcsCandidateRegistryStore(FakeObjectStore(), "http://not-gcs")
        with self.assertRaises(TypeError):
            GcsCandidateRegistryStore(FakeObjectStore(), _BUCKET).save({})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
