"""GCS-backed and in-memory implementations of `CandidateRegistryStore`.

User docs:
    Construct `GcsCandidateRegistryStore(GcsCliObjectStore(), artifact_bucket_uri)`
    to read and update `gs://<bucket>/backtest-artifacts/candidates.json`, or
    `InMemoryCandidateRegistryStore()` for zero-disk unit tests.

Maintainer docs:
    Depends only on stdlib, `forecast_data.ObjectStore`, and
    `forecasting.boundaries.candidates`. Transport failures from `ObjectStore`
    and schema/JSON decode failures always propagate (fail closed); only an
    absent registry object returns `None`.
"""
from __future__ import annotations

import pathlib
import tempfile

from forecast_data import ObjectStore
from forecasting.boundaries.candidates import (
    CANDIDATE_REGISTRY_FILENAME,
    CandidateRegistry,
    CandidateRegistryStore,
    validate_gcs_uri,
)


def _require_registry(registry: object) -> CandidateRegistry:
    if not isinstance(registry, CandidateRegistry):
        raise TypeError(f"registry must be CandidateRegistry, got {type(registry).__name__}")
    return registry


class InMemoryCandidateRegistryStore(CandidateRegistryStore):
    """Zero-disk in-memory `CandidateRegistryStore` for deterministic unit tests."""

    def __init__(self, initial: CandidateRegistry | None = None) -> None:
        self._registry: CandidateRegistry | None = None if initial is None else _require_registry(initial)

    def load(self) -> CandidateRegistry | None:
        return self._registry

    def save(self, registry: CandidateRegistry) -> str:
        self._registry = _require_registry(registry)
        return f"memory://{CANDIDATE_REGISTRY_FILENAME}"


class GcsCandidateRegistryStore(CandidateRegistryStore):
    """GCS `ObjectStore`-backed persistence for `candidates.json`."""

    def __init__(self, object_store: ObjectStore, artifact_bucket_uri: str) -> None:
        if not isinstance(object_store, ObjectStore):
            raise TypeError(f"object_store must implement ObjectStore, got {type(object_store).__name__}")
        self._object_store = object_store
        self._artifact_bucket_uri = validate_gcs_uri(artifact_bucket_uri, "artifact_bucket_uri")
        self._registry_uri = f"{self._artifact_bucket_uri}/{CANDIDATE_REGISTRY_FILENAME}"

    @property
    def artifact_bucket_uri(self) -> str:
        return self._artifact_bucket_uri

    @property
    def registry_uri(self) -> str:
        return self._registry_uri

    def load(self) -> CandidateRegistry | None:
        if not self._object_store.ls(self._registry_uri):
            return None
        with tempfile.TemporaryDirectory(prefix="forecast-candidates-") as tmp:
            local_path = pathlib.Path(tmp) / CANDIDATE_REGISTRY_FILENAME
            self._object_store.cp(self._registry_uri, local_path)
            return CandidateRegistry.from_json(local_path.read_text(encoding="utf-8"))

    def save(self, registry: CandidateRegistry) -> str:
        validated = _require_registry(registry)
        with tempfile.TemporaryDirectory(prefix="forecast-candidates-") as tmp:
            local_path = pathlib.Path(tmp) / CANDIDATE_REGISTRY_FILENAME
            local_path.write_text(validated.to_json(), encoding="utf-8")
            self._object_store.cp(local_path, self._registry_uri)
        return self._registry_uri
