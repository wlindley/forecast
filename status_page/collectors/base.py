"""Abstract `SectionCollector` interface and immutable collection types.

User docs:
    Subclass `SectionCollector` and provide a `SectionDescriptor` plus
    `collect(context)` returning a `CollectionResult` to plug a new metric
    section into the status page build pipeline.

Maintainer docs:
    Depends only on `status_page.codecs`, `status_page.history_store`, and
    `status_page.models`. `SectionDescriptor` is the single source of truth for
    section metadata; `SectionCollector` derives `section_id`, `category`,
    `title`, `description`, and `freshness_max_age_seconds` from it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from forecast_common.clock import require_utc
from forecast_common.validation import require_non_empty_str, require_pos_int
from status_page.codecs import validate_section_id
from status_page.history_store import HistoryStore
from status_page.models import (
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)

VALID_COLLECTOR_MODES: frozenset[str] = frozenset({"in_ci", "external"})


@dataclass(frozen=True)
class SectionDescriptor:
    """Immutable metadata describing one registered status-page section."""

    section_id: str
    category: SectionCategory
    title: str
    description: str
    mode: str
    freshness_max_age_seconds: int | None = None

    def __post_init__(self) -> None:
        validate_section_id(self.section_id)
        if not isinstance(self.category, SectionCategory):
            raise ValueError(f"Invalid category: {self.category!r}")
        require_non_empty_str(self.title, "title")
        require_non_empty_str(self.description, "description")
        if self.mode not in VALID_COLLECTOR_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_COLLECTOR_MODES)}, got {self.mode!r}")
        if self.freshness_max_age_seconds is not None:
            require_pos_int(self.freshness_max_age_seconds, "freshness_max_age_seconds")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.section_id,
            "category": self.category.value,
            "title": self.title,
            "description": self.description,
            "mode": self.mode,
            "freshnessMaxAgeSeconds": self.freshness_max_age_seconds,
        }


@dataclass(frozen=True)
class CollectionContext:
    """Read-only inputs supplied by `SiteBuilder` to every collector."""

    repo_dir: Path
    generated_at: datetime
    trigger: str
    app_version: str
    git: GitMetadata
    history_store: HistoryStore
    descriptors: tuple[SectionDescriptor, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo_dir", Path(self.repo_dir))
        object.__setattr__(self, "generated_at", require_utc(self.generated_at, "generated_at"))
        require_non_empty_str(self.trigger, "trigger")
        require_non_empty_str(self.app_version, "app_version")
        if not isinstance(self.git, GitMetadata):
            raise ValueError("git must be a GitMetadata instance")
        if not isinstance(self.history_store, HistoryStore):
            raise ValueError("history_store must be a HistoryStore instance")
        object.__setattr__(self, "descriptors", tuple(self.descriptors))


@dataclass(frozen=True)
class CollectionResult:
    """Immutable output of a collector before `SiteBuilder` persists history."""

    snapshot: SectionSnapshot
    history_point: HistoryPoint | None = None
    persist_latest: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, SectionSnapshot):
            raise ValueError("snapshot must be a SectionSnapshot instance")
        if self.history_point is not None and not isinstance(self.history_point, HistoryPoint):
            raise ValueError("history_point must be a HistoryPoint instance or None")
        if not isinstance(self.persist_latest, bool):
            raise ValueError("persist_latest must be a bool")


class SectionCollector(ABC):
    """Abstract base class for all in-CI and external status-page collectors."""

    @property
    @abstractmethod
    def descriptor(self) -> SectionDescriptor: ...

    @property
    def section_id(self) -> str:
        return self.descriptor.section_id

    @property
    def category(self) -> SectionCategory:
        return self.descriptor.category

    @property
    def title(self) -> str:
        return self.descriptor.title

    @property
    def description(self) -> str:
        return self.descriptor.description

    @property
    def freshness_max_age_seconds(self) -> int | None:
        return self.descriptor.freshness_max_age_seconds

    @abstractmethod
    def collect(self, context: CollectionContext) -> CollectionResult: ...


def build_error_snapshot(
    descriptor: SectionDescriptor,
    generated_at: datetime,
    summary_prefix: str,
    exc: Exception,
) -> SectionSnapshot:
    """Build a standard `ERROR` snapshot for isolated collector or corrupt-data failures."""
    return SectionSnapshot(
        section_id=descriptor.section_id,
        category=descriptor.category,
        title=descriptor.title,
        generated_at=generated_at,
        status=SectionStatus.ERROR,
        summary=f"{summary_prefix}: {exc}",
        payload={"error": str(exc), "errorType": type(exc).__name__},
        history=(),
        freshness_max_age_seconds=descriptor.freshness_max_age_seconds,
    )
