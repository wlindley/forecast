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
