"""Durable (`LocalForecasterStore`) and in-memory (`InMemoryForecasterStore`) model persistence.

User docs:
    Construct `LocalForecasterStore(root_dir, codecs)` for atomic disk-backed
    storage (`manifest.json` + `payload.bin` with SHA-256 verification) or
    `InMemoryForecasterStore(codecs)` for zero-disk unit tests and backtests.
    Pass `ForecasterRegistry` (or any `CodecLookup`) as `codecs`.

Maintainer docs:
    Depends only on stdlib, `forecast_data.models`, `forecasting.models`, and
    `forecasting.base` (zero DuckDB/SQLite/source/pickle imports). Both stores
    share payload hashing, format-version checks, spec verification, and
    anti-leakage manifest filtering (`trained_as_of_max_utc`).
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from operator import attrgetter

from forecast_data.models import validate_5m_timestamp
from forecasting.base import CodecLookup, Forecaster, LoadedForecaster
from forecasting.models import ArtifactManifest, ArtifactProvenance, SeriesRef, validate_artifact_id


def _encode_artifact(
    forecaster: Forecaster, provenance: ArtifactProvenance, codecs: CodecLookup
) -> tuple[ArtifactManifest, bytes]:
    if not isinstance(forecaster, Forecaster):
        raise TypeError(f"forecaster must implement Forecaster, got {type(forecaster).__name__}")
    if not isinstance(provenance, ArtifactProvenance):
        raise TypeError(f"provenance must be ArtifactProvenance, got {type(provenance).__name__}")
    spec = forecaster.spec
    codec = codecs.get_codec(spec.name, spec.version)
    payload = codec.serialize(forecaster)
    if not isinstance(payload, bytes):
        raise TypeError(f"codec.serialize must return bytes, got {type(payload).__name__}")
    manifest = ArtifactManifest(
        artifact_id=provenance.artifact_id, model_name=spec.name, model_version=spec.version,
        format_version=codec.format_version, series=provenance.series,
        trained_as_of_utc=provenance.trained_as_of_utc, horizon_seconds=provenance.horizon_seconds,
        target_quantile=provenance.target_quantile, history=spec.history, created_utc=provenance.created_utc,
        payload_sha256=hashlib.sha256(payload).hexdigest(), payload_bytes=len(payload), tags=provenance.tags,
    )
    return manifest, payload


def _decode_artifact(manifest: ArtifactManifest, payload: bytes, codecs: CodecLookup) -> LoadedForecaster:
    if len(payload) != manifest.payload_bytes:
        raise ValueError(f"Artifact {manifest.artifact_id!r} byte length {len(payload)} != {manifest.payload_bytes}")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != manifest.payload_sha256:
        raise ValueError(f"Artifact {manifest.artifact_id!r} SHA-256 mismatch: expected {manifest.payload_sha256}, got {digest}")
    codec = codecs.get_codec(manifest.model_name, manifest.model_version)
    if codec.format_version != manifest.format_version:
        raise ValueError(f"Format version mismatch for {manifest.artifact_id!r}: codec={codec.format_version!r}, manifest={manifest.format_version!r}")
    forecaster = codec.deserialize(payload, manifest)
    if not isinstance(forecaster, Forecaster):
        raise TypeError(f"codec.deserialize must return Forecaster, got {type(forecaster).__name__}")
    spec = forecaster.spec
    if (spec.name, spec.version, spec.history) != (manifest.model_name, manifest.model_version, manifest.history):
        raise ValueError(f"Deserialized spec mismatch for artifact {manifest.artifact_id!r}")
    return LoadedForecaster(forecaster=forecaster, manifest=manifest)


def _filter_manifests(
    manifests: Iterable[ArtifactManifest],
    *,
    series: SeriesRef | None = None,
    model_name: str | None = None,
    horizon_seconds: int | None = None,
    trained_as_of_max_utc: int | None = None,
) -> tuple[ArtifactManifest, ...]:
    if trained_as_of_max_utc is not None:
        validate_5m_timestamp(trained_as_of_max_utc)
    matched = [
        m for m in manifests
        if (series is None or m.series == series)
        and (model_name is None or m.model_name == model_name)
        and (horizon_seconds is None or m.horizon_seconds == horizon_seconds)
        and (trained_as_of_max_utc is None or m.trained_as_of_utc <= trained_as_of_max_utc)
    ]
    return tuple(sorted(matched, key=attrgetter("trained_as_of_utc", "artifact_id")))


class InMemoryForecasterStore:
    """Zero-disk in-memory `ForecasterStore` for fast unit tests and backtests."""

    def __init__(self, codecs: CodecLookup) -> None:
        self._codecs = codecs
        self._entries: dict[str, tuple[ArtifactManifest, bytes]] = {}

    def save(self, forecaster: Forecaster, provenance: ArtifactProvenance, *, overwrite: bool = False) -> ArtifactManifest:
        manifest, payload = _encode_artifact(forecaster, provenance, self._codecs)
        if not overwrite and manifest.artifact_id in self._entries:
            raise FileExistsError(f"Artifact already exists: {manifest.artifact_id!r}")
        self._entries[manifest.artifact_id] = (manifest, payload)
        return manifest

    def get_manifest(self, artifact_id: str) -> ArtifactManifest:
        aid = validate_artifact_id(artifact_id)
        if aid not in self._entries:
            raise KeyError(aid)
        return self._entries[aid][0]

    def load(self, artifact_id: str) -> LoadedForecaster:
        aid = validate_artifact_id(artifact_id)
        if aid not in self._entries:
            raise KeyError(aid)
        manifest, payload = self._entries[aid]
        return _decode_artifact(manifest, payload, self._codecs)

    def list_manifests(
        self, *, series: SeriesRef | None = None, model_name: str | None = None,
        horizon_seconds: int | None = None, trained_as_of_max_utc: int | None = None,
    ) -> tuple[ArtifactManifest, ...]:
        return _filter_manifests(
            (m for m, _ in self._entries.values()),
            series=series, model_name=model_name, horizon_seconds=horizon_seconds,
            trained_as_of_max_utc=trained_as_of_max_utc,
        )

    def delete(self, artifact_id: str) -> None:
        aid = validate_artifact_id(artifact_id)
        if aid not in self._entries:
            raise KeyError(aid)
        del self._entries[aid]
