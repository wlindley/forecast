"""External snapshot collector for `agents-vm` / out-of-band status sections.

User docs:
    Instantiate `ExternalSnapshotCollector(...)` for any section whose
    pre-aggregated `latest.json` and `history.jsonl` are pushed to the
    `status-data` branch externally (e.g., forecasting models, pipeline health,
    and Ops/Harness token spend). Missing snapshots emit `status="pending"`,
    expired snapshots emit `status="stale"`, and corrupt files emit
    `status="error"`.

Maintainer docs:
    Depends on `status_page.collectors.base`, `status_page.history_store`, and
    `status_page.models`. Valid snapshots retain `latest.generated_at` so
    `manifest.json` reflects when the upstream producer actually updated data
    rather than when GitHub Pages rebuilt.
"""
from __future__ import annotations

from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.history_store import HistoryStoreError
from status_page.models import (
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)

DEFAULT_EXTERNAL_FRESHNESS_SECONDS = 36 * 3600


class ExternalSnapshotCollector(SectionCollector):
    """Reads an externally published section snapshot and checks freshness."""

    def __init__(
        self,
        section_id: str,
        category: SectionCategory,
        title: str,
        description: str,
        *,
        freshness_max_age_seconds: int = DEFAULT_EXTERNAL_FRESHNESS_SECONDS,
    ) -> None:
        self._descriptor = SectionDescriptor(
            section_id=section_id,
            category=category,
            title=title,
            description=description,
            mode="external",
            freshness_max_age_seconds=freshness_max_age_seconds,
        )

    @property
    def descriptor(self) -> SectionDescriptor:
        return self._descriptor

    def collect(self, context: CollectionContext) -> CollectionResult:
        try:
            latest = context.history_store.load_latest(self.section_id)
            history = context.history_store.load_history(self.section_id)
        except HistoryStoreError as exc:
            return CollectionResult(snapshot=self._error_snapshot(context, exc))
        if latest is None:
            return CollectionResult(snapshot=self._pending_snapshot(context, history))
        return CollectionResult(snapshot=self._evaluated_snapshot(context, latest, history))

    def _pending_snapshot(
        self, context: CollectionContext, history: tuple[HistoryPoint, ...]
    ) -> SectionSnapshot:
        return SectionSnapshot(
            section_id=self.section_id,
            category=self.category,
            title=self.title,
            generated_at=context.generated_at,
            status=SectionStatus.PENDING,
            summary=f"Awaiting first {self.title} snapshot.",
            payload={
                "configured": True,
                "awaitingFirstSnapshot": True,
                "description": self.description,
            },
            history=history,
            freshness_max_age_seconds=self.freshness_max_age_seconds,
        )

    def _error_snapshot(
        self, context: CollectionContext, exc: HistoryStoreError
    ) -> SectionSnapshot:
        return SectionSnapshot(
            section_id=self.section_id,
            category=self.category,
            title=self.title,
            generated_at=context.generated_at,
            status=SectionStatus.ERROR,
            summary=f"Corrupt snapshot data: {exc}",
            payload={"error": str(exc), "errorType": type(exc).__name__},
            history=(),
            freshness_max_age_seconds=self.freshness_max_age_seconds,
        )

    def _evaluated_snapshot(
        self,
        context: CollectionContext,
        latest: SectionSnapshot,
        history: tuple[HistoryPoint, ...],
    ) -> SectionSnapshot:
        max_age = self.freshness_max_age_seconds
        assert max_age is not None
        age_seconds = max(0.0, (context.generated_at - latest.generated_at).total_seconds())
        status, summary = _resolve_status_and_summary(latest, age_seconds, max_age)
        # Preserve `latest.generated_at` so the SPA shows true upstream data age,
        # not the timestamp of a CI/nightly static site rebuild.
        return SectionSnapshot(
            section_id=self.section_id,
            category=self.category,
            title=self.title,
            generated_at=latest.generated_at,
            status=status,
            summary=summary,
            payload=latest.payload,
            history=history if history else latest.history,
            freshness_max_age_seconds=max_age,
        )


def _resolve_status_and_summary(
    latest: SectionSnapshot, age_seconds: float, max_age: int
) -> tuple[SectionStatus, str]:
    if latest.status in (SectionStatus.ERROR, SectionStatus.PENDING):
        return latest.status, latest.summary
    if age_seconds > max_age:
        age_hours = round(age_seconds / 3600, 1)
        max_hours = round(max_age / 3600, 1)
        detail = f"Snapshot is stale ({age_hours}h old; max {max_hours}h)"
        summary = f"{detail}: {latest.summary}" if latest.summary else detail
        return SectionStatus.STALE, summary
    return latest.status, latest.summary
