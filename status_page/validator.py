from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from forecast_common import extract_trace_paths
from status_page.codecs import read_json_object
from status_page.models import (
    SCHEMA_VERSION,
    ManifestEntry,
    SectionSnapshot,
    SiteManifest,
)

MANIFEST_REL_PATH = Path("data") / "manifest.json"


class ValidationError(RuntimeError):

    def __init__(self, errors: tuple[str, ...]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        return read_json_object(path, label)
    except ValueError as exc:
        raise ValidationError((str(exc),)) from exc


def _validate_trace_shards(out_dir: Path, snapshot: SectionSnapshot) -> list[str]:
    try:
        trace_paths = extract_trace_paths(snapshot.payload)
    except ValueError as exc:
        return [f"Invalid tracePath in {snapshot.section_id!r}: {exc}"]
    errors: list[str] = []
    for tp in trace_paths:
        path = out_dir / tp
        if not path.is_file():
            errors.append(f"Missing trace shard for {snapshot.section_id!r}: {path}")
            continue
        try:
            _read_json_object(path, f"trace shard {tp!r}")
        except ValidationError as exc:
            errors.append(f"Invalid trace shard {path}: {exc}")
    return errors


def _validate_companion_horizons(out_dir: Path, snapshot: SectionSnapshot) -> list[str]:
    raw_horizons = snapshot.payload.get("horizons")
    if not isinstance(raw_horizons, (list, tuple)):
        return []
    errors: list[str] = []
    for item in raw_horizons:
        if not isinstance(item, Mapping):
            continue
        comp_id, data_path = item.get("sectionId"), item.get("dataPath")
        if not isinstance(comp_id, str) or not isinstance(data_path, str):
            errors.append(f"Invalid companion horizon reference in {snapshot.section_id!r}")
            continue
        comp_path = out_dir / data_path
        if not comp_path.is_file():
            errors.append(f"Missing companion section file for {comp_id!r}: {comp_path}")
            continue
        try:
            comp_snap = SectionSnapshot.from_dict(_read_json_object(comp_path, f"companion {comp_id!r}"))
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"Invalid companion section file {comp_path}: {exc}")
            continue
        if comp_snap.section_id != comp_id or comp_snap.schema_version != SCHEMA_VERSION:
            errors.append(f"Companion section mismatch for {comp_id!r} in {comp_path}")
        else:
            errors.extend(_validate_trace_shards(out_dir, comp_snap))
    return errors


def _validate_section_file(out_dir: Path, entry: ManifestEntry) -> list[str]:
    path = out_dir / entry.data_path
    if not path.is_file():
        return [f"Missing section file for {entry.section_id!r}: {path}"]
    try:
        raw = _read_json_object(path, f"section {entry.section_id!r}")
        snapshot = SectionSnapshot.from_dict(raw)
    except (ValidationError, KeyError, TypeError, ValueError) as exc:
        return [f"Invalid section file {path}: {exc}"]
    errors: list[str] = []
    if snapshot.schema_version != SCHEMA_VERSION:
        errors.append(f"Unsupported schemaVersion {snapshot.schema_version} in {path}")
    if snapshot.content_hash != entry.content_hash:
        errors.append(
            f"Content hash mismatch for {entry.section_id!r}: "
            f"manifest={entry.content_hash}, file={snapshot.content_hash}"
        )
    elif snapshot.to_manifest_entry() != entry:
        errors.append(f"Manifest entry metadata drift for {entry.section_id!r}")
    errors.extend(_validate_trace_shards(out_dir, snapshot))
    errors.extend(_validate_companion_horizons(out_dir, snapshot))
    return errors


def validate_bundle(out_dir: Path) -> SiteManifest:
    root = Path(out_dir)
    manifest_path = root / MANIFEST_REL_PATH
    if not manifest_path.is_file():
        raise ValidationError((f"Missing manifest file: {manifest_path}",))
    raw = _read_json_object(manifest_path, "manifest")
    try:
        manifest = SiteManifest.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError((f"Invalid manifest schema at {manifest_path}: {exc}",)) from exc
    errors: list[str] = []
    if manifest.schema_version != SCHEMA_VERSION:
        errors.append(
            f"Unsupported manifest schemaVersion {manifest.schema_version} "
            f"(expected {SCHEMA_VERSION})"
        )
    for entry in manifest.sections:
        errors.extend(_validate_section_file(root, entry))
    if errors:
        raise ValidationError(tuple(errors))
    return manifest
