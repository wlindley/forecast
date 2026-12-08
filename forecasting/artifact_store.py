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
import json
import os
import pathlib
import shutil
import tempfile
from collections.abc import Iterable
from operator import attrgetter

from forecast_data.models import validate_5m_timestamp
from forecasting.base import CodecLookup, Forecaster, ForecasterStore, LoadedForecaster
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


class InMemoryForecasterStore(ForecasterStore):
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


def _swap_artifact_dir(stage_dir: pathlib.Path, target_dir: pathlib.Path, *, overwrite: bool) -> None:
    if not target_dir.exists():
        os.rename(stage_dir, target_dir)
        return
    if not overwrite:
        raise FileExistsError(f"Artifact already exists: {target_dir.name!r}")
    backup_dir = pathlib.Path(tempfile.mkdtemp(prefix=".backup-", dir=target_dir.parent))
    backup_dir.rmdir()
    os.rename(target_dir, backup_dir)
    try:
        os.rename(stage_dir, target_dir)
    except Exception:
        os.rename(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


class LocalForecasterStore(ForecasterStore):
    """Atomic filesystem-backed `ForecasterStore` (`manifest.json` + `payload.bin`)."""

    def __init__(self, root_dir: pathlib.Path | str, codecs: CodecLookup) -> None:
        self._root_dir = pathlib.Path(root_dir)
        self._codecs = codecs

    def _artifact_dir(self, artifact_id: str) -> pathlib.Path:
        return self._root_dir / validate_artifact_id(artifact_id)

    def save(self, forecaster: Forecaster, provenance: ArtifactProvenance, *, overwrite: bool = False) -> ArtifactManifest:
        manifest, payload = _encode_artifact(forecaster, provenance, self._codecs)
        self._root_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self._artifact_dir(manifest.artifact_id)
        if target_dir.exists() and not overwrite:
            raise FileExistsError(f"Artifact already exists: {manifest.artifact_id!r}")
        stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=".stage-", dir=self._root_dir))
        try:
            (stage_dir / "payload.bin").write_bytes(payload)
            manifest_json = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
            (stage_dir / "manifest.json").write_text(manifest_json, encoding="utf-8")
            _swap_artifact_dir(stage_dir, target_dir, overwrite=overwrite)
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
        return manifest

    def get_manifest(self, artifact_id: str) -> ArtifactManifest:
        manifest_path = self._artifact_dir(artifact_id) / "manifest.json"
        if not manifest_path.is_file():
            raise KeyError(artifact_id)
        return ArtifactManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))

    def load(self, artifact_id: str) -> LoadedForecaster:
        manifest = self.get_manifest(artifact_id)
        payload_path = self._artifact_dir(artifact_id) / "payload.bin"
        if not payload_path.is_file():
            raise ValueError(f"Artifact {artifact_id!r} missing payload.bin")
        return _decode_artifact(manifest, payload_path.read_bytes(), self._codecs)

    def list_manifests(
        self, *, series: SeriesRef | None = None, model_name: str | None = None,
        horizon_seconds: int | None = None, trained_as_of_max_utc: int | None = None,
    ) -> tuple[ArtifactManifest, ...]:
        if not self._root_dir.is_dir():
            return ()
        manifests: list[ArtifactManifest] = []
        for entry in sorted(self._root_dir.iterdir()):
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            manifest_path = entry / "manifest.json"
            if manifest_path.is_file():
                manifests.append(ArtifactManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8"))))
        return _filter_manifests(
            manifests, series=series, model_name=model_name,
            horizon_seconds=horizon_seconds, trained_as_of_max_utc=trained_as_of_max_utc,
        )

    def delete(self, artifact_id: str) -> None:
        target_dir = self._artifact_dir(artifact_id)
        if not target_dir.is_dir():
            raise KeyError(artifact_id)
        shutil.rmtree(target_dir)
