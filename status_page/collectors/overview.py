"""In-CI `OverviewCollector` emitting build metadata and roadmap summary.

User docs:
    Produces the live `overview` section (`data/sections/overview.json`) with
    current git HEAD metadata, deploy trigger, app version, registered section
    roadmap, and an append-only build history point.

Maintainer docs:
    Depends on `status_page.codecs`, `status_page.collectors.base`, and
    `status_page.models`. `OverviewCollector` is read-only; `SiteBuilder`
    persists its emitted `history_point` and `latest.json` into `HistoryStore`.
"""
from __future__ import annotations

from forecast_common.clock import format_iso_utc
from forecast_common.validation import require_non_empty_str
from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.models import (
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)

DEFAULT_OVERVIEW_FRESHNESS_SECONDS = 36 * 3600


class OverviewCollector(SectionCollector):
    """In-CI collector for the top-level System Overview section."""

    def __init__(
        self,
        *,
        repository: str = "wlindley/forecast",
        freshness_max_age_seconds: int = DEFAULT_OVERVIEW_FRESHNESS_SECONDS,
    ) -> None:
        self._repository = require_non_empty_str(repository, "repository")
        self._descriptor = SectionDescriptor(
            section_id="overview",
            category=SectionCategory.OVERVIEW,
            title="System Overview",
            description="Build metadata, deployment cadence, and section roadmap health.",
            mode="in_ci",
            freshness_max_age_seconds=freshness_max_age_seconds,
        )

    @property
    def descriptor(self) -> SectionDescriptor:
        return self._descriptor

    def collect(self, context: CollectionContext) -> CollectionResult:
        history_point = _build_history_point(context)
        payload = {
            "repository": self._repository,
            "trigger": context.trigger,
            "appVersion": context.app_version,
            "git": context.git.to_dict(),
            "sections": [item.to_dict() for item in context.descriptors],
        }
        snapshot = SectionSnapshot(
            section_id=self.section_id,
            category=self.category,
            title=self.title,
            generated_at=context.generated_at,
            status=SectionStatus.OK,
            summary=f"Build {context.git.short_sha} ({context.trigger})",
            payload=payload,
            history=context.history_store.load_history(self.section_id),
            freshness_max_age_seconds=self.freshness_max_age_seconds,
        )
        return CollectionResult(snapshot=snapshot, history_point=history_point, persist_latest=True)


def _build_history_point(context: CollectionContext) -> HistoryPoint:
    # Include timestamp, short SHA, and trigger in point_id so exact retries
    # deduplicate cleanly while nightly rebuilds on the same SHA still record.
    point_id = f"{format_iso_utc(context.generated_at)}-{context.git.short_sha}-{context.trigger}"
    return HistoryPoint(
        point_id=point_id,
        timestamp=context.generated_at,
        metrics={
            "gitShortSha": context.git.short_sha,
            "trigger": context.trigger,
            "appVersion": context.app_version,
        },
    )
