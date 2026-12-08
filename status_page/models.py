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
    "canonical_json",
    "compute_content_hash",
    "format_iso_utc",
    "parse_iso_utc",
    "validate_section_id",
    "validate_sha256_hex",
]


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
