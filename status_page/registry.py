"""Pluggable collector registry and default section wiring for `status_page`.

User docs:
    Use `create_default_registry()` for the standard `wlindley/forecast` status
    site, or construct `CollectorRegistry([...])` to register custom sections.
    Future issues add or replace one entry in `create_default_registry()`
    without modifying core build plumbing.

Maintainer docs:
    Depends only on `status_page.collectors.*` and `status_page.models`.
    Preserves deterministic registration order and rejects duplicate section IDs
    at registration time.
"""
from __future__ import annotations

from collections.abc import Sequence

from status_page.collectors.base import SectionCollector, SectionDescriptor
from status_page.collectors.code_quality import CodeQualityCollector
from status_page.collectors.external import ExternalSnapshotCollector
from status_page.collectors.overview import OverviewCollector
from status_page.models import SectionCategory


class DuplicateCollectorError(ValueError):
    """Raised when two collectors attempt to register the same `section_id`."""


class CollectorRegistry:
    """Ordered registry mapping unique `section_id` slugs to `SectionCollector`s."""

    def __init__(self, collectors: Sequence[SectionCollector] = ()) -> None:
        self._collectors: dict[str, SectionCollector] = {}
        for collector in collectors:
            self.register(collector)

    def register(self, collector: SectionCollector) -> None:
        if not isinstance(collector, SectionCollector):
            raise TypeError(f"Expected SectionCollector, got {type(collector).__name__}")
        if collector.section_id in self._collectors:
            raise DuplicateCollectorError(
                f"Duplicate collector for section_id: {collector.section_id!r}"
            )
        self._collectors[collector.section_id] = collector

    def get(self, section_id: str) -> SectionCollector:
        return self._collectors[section_id]

    def collectors(self) -> tuple[SectionCollector, ...]:
        return tuple(self._collectors.values())

    def descriptors(self) -> tuple[SectionDescriptor, ...]:
        return tuple(collector.descriptor for collector in self._collectors.values())

    def section_ids(self) -> tuple[str, ...]:
        return tuple(self._collectors.keys())

    def __len__(self) -> int:
        return len(self._collectors)

    def __contains__(self, section_id: object) -> bool:
        return section_id in self._collectors


_DEFAULT_EXTERNAL_SPECS: tuple[tuple[str, SectionCategory, str, str], ...] = (
    (
        "active_model",
        SectionCategory.FORECASTING,
        "Active Forecaster",
        "Active Forecaster timeline and stitched 30-day accuracy.",
    ),
    (
        "models",
        SectionCategory.FORECASTING,
        "Model Performance",
        "Top-N model leaderboard, exceedance rates, and backtests.",
    ),
    (
        "pipeline_health",
        SectionCategory.PIPELINE,
        "Data Pipeline Health",
        "Source freshness, 5m completeness, reconciliation, and backups.",
    ),
    (
        "ops_harness",
        SectionCategory.OPS,
        "Ops & Harness",
        "Issue-agent throughput, auto-deploy status, token use, and spend.",
    ),
)


DEFAULT_CODE_REVIEW_FRESHNESS_SECONDS = 48 * 3600


def create_default_registry(*, repository: str = "wlindley/forecast") -> CollectorRegistry:
    """Create the default `wlindley/forecast` status-page section registry."""
    pre_quality = _DEFAULT_EXTERNAL_SPECS[:3]
    post_quality = _DEFAULT_EXTERNAL_SPECS[3:]
    collectors: list[SectionCollector] = [OverviewCollector(repository=repository)]
    collectors.extend(ExternalSnapshotCollector(*spec) for spec in pre_quality)
    collectors.append(CodeQualityCollector(repository=repository))
    collectors.append(
        ExternalSnapshotCollector(
            "code_review",
            SectionCategory.QUALITY,
            "Qualitative Code Review",
            "Advisory nightly BARS LLM review across module depth, cohesion, tests, and ergonomics.",
            freshness_max_age_seconds=DEFAULT_CODE_REVIEW_FRESHNESS_SECONDS,
        )
    )
    collectors.extend(ExternalSnapshotCollector(*spec) for spec in post_quality)
    return CollectorRegistry(collectors)
