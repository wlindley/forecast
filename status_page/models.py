"""Immutable domain models for `status_page` snapshots and `manifest.json`.

User docs:
    Construct published sections and site manifests through these frozen
    dataclasses so invalid IDs, naive timestamps, and non-JSON payloads fail
    fast before writing public artifacts.

Maintainer docs:
    Depends only on `status_page.codecs` (stdlib-only). Derived values such as
    `data_path`, `content_hash`, and `ManifestEntry` are computed from a single
    source of truth (`SectionSnapshot`) rather than stored separately.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from status_page.codecs import (
    canonical_json,
    compute_content_hash,
    format_iso_utc,
    freeze_json_object,
    parse_iso_utc,
    require_non_empty_str,
    require_utc,
    thaw_json,
    validate_hex_sha,
    validate_section_id,
    validate_sha256_hex,
)

SCHEMA_VERSION = 1

__all__ = [
    "SCHEMA_VERSION",
    "SectionStatus",
    "SectionCategory",
    "GitMetadata",
    "HistoryPoint",
    "ManifestEntry",
    "SectionSnapshot",
    "SiteManifest",
    "canonical_json",
    "compute_content_hash",
    "format_iso_utc",
    "parse_iso_utc",
    "section_data_path",
    "validate_section_id",
    "validate_sha256_hex",
]


def section_data_path(section_id: str) -> str:
    """Return the canonical relative bundle path for a section JSON payload."""
    return f"data/sections/{validate_section_id(section_id)}.json"


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _validate_section_meta(
    section_id: str,
    category: SectionCategory,
    title: str,
    status: SectionStatus,
    summary: str,
) -> None:
    validate_section_id(section_id)
    if not isinstance(category, SectionCategory):
        raise ValueError(f"Invalid category: {category!r}")
    require_non_empty_str(title, "title")
    if not isinstance(status, SectionStatus):
        raise ValueError(f"Invalid status: {status!r}")
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")


class SectionStatus(StrEnum):
    """Health/freshness state emitted in both section payloads and `manifest.json`."""

    OK = "ok"
    STALE = "stale"
    PENDING = "pending"
    ERROR = "error"


class SectionCategory(StrEnum):
    """Top-level roadmap grouping used for navigation on the status SPA."""

    OVERVIEW = "overview"
    FORECASTING = "forecasting"
    PIPELINE = "pipeline"
    QUALITY = "quality"
    OPS = "ops"


@dataclass(frozen=True)
class GitMetadata:
    """Immutable commit metadata embedded in `manifest.json` and Overview."""

    sha: str
    short_sha: str
    commit_time: datetime

    def __post_init__(self) -> None:
        validate_hex_sha(self.sha, "sha")
        validate_hex_sha(self.short_sha, "short_sha")
        if not self.sha.startswith(self.short_sha):
            raise ValueError("short_sha must be a prefix of sha")
        object.__setattr__(self, "commit_time", require_utc(self.commit_time, "commit_time"))

    def to_dict(self) -> dict[str, str]:
        return {
            "gitSha": self.sha,
            "gitShortSha": self.short_sha,
            "gitCommitTime": format_iso_utc(self.commit_time),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GitMetadata:
        return cls(
            sha=str(data["gitSha"]),
            short_sha=str(data["gitShortSha"]),
            commit_time=parse_iso_utc(str(data["gitCommitTime"]), "gitCommitTime"),
        )


@dataclass(frozen=True)
class HistoryPoint:
    """One deduplicated time-series point stored in `history.jsonl`."""

    point_id: str
    timestamp: datetime
    metrics: Mapping[str, Any]

    def __post_init__(self) -> None:
        require_non_empty_str(self.point_id, "point_id")
        object.__setattr__(self, "timestamp", require_utc(self.timestamp, "timestamp"))
        object.__setattr__(self, "metrics", freeze_json_object(self.metrics, "metrics"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pointId": self.point_id,
            "timestamp": format_iso_utc(self.timestamp),
            "metrics": thaw_json(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HistoryPoint:
        return cls(
            point_id=str(data["pointId"]),
            timestamp=parse_iso_utc(str(data["timestamp"]), "timestamp"),
            metrics=data["metrics"],
        )


@dataclass(frozen=True)
class ManifestEntry:
    """Summary metadata for one section inside `data/manifest.json`."""

    section_id: str
    category: SectionCategory
    title: str
    status: SectionStatus
    updated_at: datetime
    data_path: str
    content_hash: str
    summary: str

    def __post_init__(self) -> None:
        _validate_section_meta(self.section_id, self.category, self.title, self.status, self.summary)
        object.__setattr__(self, "updated_at", require_utc(self.updated_at, "updated_at"))
        expected_path = section_data_path(self.section_id)
        if self.data_path != expected_path:
            raise ValueError(f"data_path must be {expected_path!r}, got {self.data_path!r}")
        validate_sha256_hex(self.content_hash, "content_hash")

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.section_id,
            "category": self.category.value,
            "title": self.title,
            "status": self.status.value,
            "updatedAt": format_iso_utc(self.updated_at),
            "dataPath": self.data_path,
            "contentHash": self.content_hash,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ManifestEntry:
        return cls(
            section_id=str(data["id"]),
            category=SectionCategory(str(data["category"])),
            title=str(data["title"]),
            status=SectionStatus(str(data["status"])),
            updated_at=parse_iso_utc(str(data["updatedAt"]), "updatedAt"),
            data_path=str(data["dataPath"]),
            content_hash=str(data["contentHash"]),
            summary=str(data["summary"]),
        )


@dataclass(frozen=True)
class SectionSnapshot:
    """Complete published payload for `data/sections/<section_id>.json`."""

    section_id: str
    category: SectionCategory
    title: str
    generated_at: datetime
    status: SectionStatus
    summary: str
    payload: Mapping[str, Any]
    history: tuple[HistoryPoint, ...] = ()
    freshness_max_age_seconds: int | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_section_meta(self.section_id, self.category, self.title, self.status, self.summary)
        object.__setattr__(self, "generated_at", require_utc(self.generated_at, "generated_at"))
        object.__setattr__(self, "payload", freeze_json_object(self.payload, "payload"))
        history_tuple = tuple(self.history)
        if not all(isinstance(pt, HistoryPoint) for pt in history_tuple):
            raise ValueError("history items must be HistoryPoint instances")
        object.__setattr__(self, "history", history_tuple)
        if self.freshness_max_age_seconds is not None:
            _require_positive_int(self.freshness_max_age_seconds, "freshness_max_age_seconds")
        _require_positive_int(self.schema_version, "schema_version")

    @property
    def data_path(self) -> str:
        return section_data_path(self.section_id)

    @property
    def content_hash(self) -> str:
        return compute_content_hash(self.to_dict())

    def to_manifest_entry(self) -> ManifestEntry:
        """Derive the matching `ManifestEntry` directly from this snapshot."""
        return ManifestEntry(
            section_id=self.section_id,
            category=self.category,
            title=self.title,
            status=self.status,
            updated_at=self.generated_at,
            data_path=self.data_path,
            content_hash=self.content_hash,
            summary=self.summary,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "sectionId": self.section_id,
            "category": self.category.value,
            "title": self.title,
            "generatedAt": format_iso_utc(self.generated_at),
            "status": self.status.value,
            "freshnessMaxAgeSeconds": self.freshness_max_age_seconds,
            "summary": self.summary,
            "payload": thaw_json(self.payload),
            "history": [pt.to_dict() for pt in self.history],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SectionSnapshot:
        raw_max_age = data.get("freshnessMaxAgeSeconds")
        raw_history = data.get("history", ())
        if not isinstance(raw_history, list):
            raise ValueError("history must be a list")
        return cls(
            schema_version=data["schemaVersion"],
            section_id=str(data["sectionId"]),
            category=SectionCategory(str(data["category"])),
            title=str(data["title"]),
            generated_at=parse_iso_utc(str(data["generatedAt"]), "generatedAt"),
            status=SectionStatus(str(data["status"])),
            freshness_max_age_seconds=raw_max_age,
            summary=str(data["summary"]),
            payload=data["payload"],
            history=tuple(HistoryPoint.from_dict(item) for item in raw_history),
        )


@dataclass(frozen=True)
class SiteManifest:
    """Top-level `data/manifest.json` polled by the SPA to detect updates."""

    app_version: str
    generated_at: datetime
    trigger: str
    git: GitMetadata
    sections: tuple[ManifestEntry, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.app_version, "app_version")
        object.__setattr__(self, "generated_at", require_utc(self.generated_at, "generated_at"))
        require_non_empty_str(self.trigger, "trigger")
        if not isinstance(self.git, GitMetadata):
            raise ValueError("git must be a GitMetadata instance")
        entries = tuple(self.sections)
        if not all(isinstance(item, ManifestEntry) for item in entries):
            raise ValueError("sections items must be ManifestEntry instances")
        seen: set[str] = set()
        for entry in entries:
            if entry.section_id in seen:
                raise ValueError(f"Duplicate section_id in manifest: {entry.section_id!r}")
            seen.add(entry.section_id)
        object.__setattr__(self, "sections", entries)
        _require_positive_int(self.schema_version, "schema_version")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "appVersion": self.app_version,
            "generatedAt": format_iso_utc(self.generated_at),
            "trigger": self.trigger,
            **self.git.to_dict(),
            "sections": [entry.to_dict() for entry in self.sections],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SiteManifest:
        raw_sections = data["sections"]
        if not isinstance(raw_sections, list):
            raise ValueError("sections must be a list")
        return cls(
            schema_version=data["schemaVersion"],
            app_version=str(data["appVersion"]),
            generated_at=parse_iso_utc(str(data["generatedAt"]), "generatedAt"),
            trigger=str(data["trigger"]),
            git=GitMetadata.from_dict(data),
            sections=tuple(ManifestEntry.from_dict(item) for item in raw_sections),
        )
