"""Section collectors for the `status_page` static data pipeline.

User docs:
    Implement `SectionCollector` (or instantiate `ExternalSnapshotCollector`)
    and register it in `status_page.registry` to add a new status page section.

Maintainer docs:
    Depends on `status_page.models`, `status_page.codecs`, and
    `status_page.history_store`. Collectors are pure read-only transforms over
    `CollectionContext`; `status_page.builder` performs all writes.
"""
from __future__ import annotations

from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.collectors.external import ExternalSnapshotCollector
from status_page.collectors.overview import OverviewCollector

__all__ = [
    "CollectionContext",
    "CollectionResult",
    "ExternalSnapshotCollector",
    "OverviewCollector",
    "SectionCollector",
    "SectionDescriptor",
]
