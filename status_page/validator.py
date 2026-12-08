"""Read-only validator for emitted `status_page` static data bundles.

User docs:
    Call `validate_bundle(out_dir)` after building (or in CI) to verify that
    `data/manifest.json` and every referenced `data/sections/<id>.json` file
    exist, conform to `SCHEMA_VERSION`, and match their SHA-256 `contentHash`.

Maintainer docs:
    Depends only on `status_page.models`. Kept separate from
    `status_page.builder` so read-only validation stays decoupled from
    collectors, git, and history persistence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from status_page.models import (
    SCHEMA_VERSION,
    ManifestEntry,
    SectionSnapshot,
    SiteManifest,
)

MANIFEST_REL_PATH = Path("data") / "manifest.json"


class ValidationError(RuntimeError):
    """Raised when an emitted status-page data bundle fails validation."""

    def __init__(self, errors: tuple[str, ...]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError((f"Failed reading {label} at {path}: {exc}",)) from exc
    if not isinstance(raw, dict):
        raise ValidationError((f"{label} at {path} must be a JSON object",))
    return raw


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
    return errors


def validate_bundle(out_dir: Path) -> SiteManifest:
    """Validate `data/manifest.json` and every referenced section file."""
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
