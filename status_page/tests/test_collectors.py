"""Boundary unit tests for `status_page.collectors` (base, overview, external)."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    SectionDescriptor,
)
from status_page.collectors.overview import OverviewCollector
from status_page.models import (
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionStatus,
)
from status_page.tests.fakes import InMemoryHistoryStore

_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
_SHORT = "a1b2c3d"
_T0 = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
_T1 = datetime(2026, 12, 8, 4, 0, 0, tzinfo=timezone.utc)


def _make_git() -> GitMetadata:
    return GitMetadata(sha=_SHA, short_sha=_SHORT, commit_time=_T0)


def _make_context(
    store: InMemoryHistoryStore,
    *,
    generated_at: datetime = _T1,
    trigger: str = "push",
    app_version: str = "0.1.0",
    descriptors: tuple[SectionDescriptor, ...] = (),
) -> CollectionContext:
    return CollectionContext(
        repo_dir=Path("/tmp/fake-repo"),
        generated_at=generated_at,
        trigger=trigger,
        app_version=app_version,
        git=_make_git(),
        history_store=store,
        descriptors=descriptors,
    )


class CollectorBaseTest(unittest.TestCase):
    def test_section_descriptor_validates_fields_and_serializes(self) -> None:
        desc = SectionDescriptor(
            section_id="overview",
            category=SectionCategory.OVERVIEW,
            title="System Overview",
            description="Build and roadmap summary.",
            mode="in_ci",
            freshness_max_age_seconds=3600,
        )
        self.assertEqual(
            desc.to_dict(),
            {
                "id": "overview",
                "category": "overview",
                "title": "System Overview",
                "description": "Build and roadmap summary.",
                "mode": "in_ci",
                "freshnessMaxAgeSeconds": 3600,
            },
        )

    def test_section_descriptor_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            SectionDescriptor("BadId", SectionCategory.OVERVIEW, "T", "D", "in_ci")
        with self.assertRaises(ValueError):
            SectionDescriptor("overview", SectionCategory.OVERVIEW, " ", "D", "in_ci")
        with self.assertRaises(ValueError):
            SectionDescriptor("overview", SectionCategory.OVERVIEW, "T", "", "in_ci")
        with self.assertRaises(ValueError):
            SectionDescriptor("overview", SectionCategory.OVERVIEW, "T", "D", "invalid")
        with self.assertRaises(ValueError):
            SectionDescriptor("overview", SectionCategory.OVERVIEW, "T", "D", "in_ci", 0)
        with self.assertRaises(ValueError):
            SectionDescriptor("overview", "bad", "T", "D", "in_ci")  # type: ignore[arg-type]

    def test_collection_context_and_result_validate_types(self) -> None:
        store = InMemoryHistoryStore()
        with self.assertRaises(ValueError):
            _make_context(store, generated_at=datetime(2026, 12, 8, 4, 0, 0))
        with self.assertRaises(ValueError):
            _make_context(store, trigger=" ")
        with self.assertRaises(ValueError):
            _make_context(store, app_version="")
        with self.assertRaises(ValueError):
            CollectionContext(Path("/tmp"), _T1, "push", "1", "bad", store)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CollectionContext(Path("/tmp"), _T1, "push", "1", _make_git(), "bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CollectionResult("bad")  # type: ignore[arg-type]
        snap = OverviewCollector().collect(_make_context(store)).snapshot
        with self.assertRaises(ValueError):
            CollectionResult(snap, history_point="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CollectionResult(snap, persist_latest="yes")  # type: ignore[arg-type]

    def test_section_collector_abc_cannot_be_instantiated_directly(self) -> None:
        with self.assertRaises(TypeError):
            SectionCollector()  # type: ignore[abstract]


class OverviewCollectorTest(unittest.TestCase):
    def test_emits_git_metadata_roadmap_and_history_point(self) -> None:
        store = InMemoryHistoryStore()
        prior = HistoryPoint("prev-1", _T0, {"gitShortSha": _SHORT, "trigger": "schedule"})
        store.append_history("overview", prior)
        collector = OverviewCollector(repository="wlindley/forecast")
        ctx = _make_context(store, descriptors=(collector.descriptor,))

        result = collector.collect(ctx)

        self.assertIsInstance(result, CollectionResult)
        self.assertTrue(result.persist_latest)
        self.assertEqual(result.snapshot.section_id, "overview")
        self.assertEqual(result.snapshot.category, SectionCategory.OVERVIEW)
        self.assertEqual(result.snapshot.status, SectionStatus.OK)
        self.assertEqual(result.snapshot.payload["repository"], "wlindley/forecast")
        self.assertEqual(result.snapshot.payload["trigger"], "push")
        self.assertEqual(result.snapshot.payload["appVersion"], "0.1.0")
        self.assertEqual(result.snapshot.payload["git"]["gitShortSha"], _SHORT)
        self.assertEqual(len(result.snapshot.payload["sections"]), 1)
        self.assertEqual(result.snapshot.history, (prior,))
        self.assertIsNotNone(result.history_point)
        assert result.history_point is not None
        self.assertEqual(result.history_point.timestamp, _T1)
        self.assertEqual(result.history_point.metrics["gitShortSha"], _SHORT)
        self.assertEqual(result.history_point.metrics["trigger"], "push")

    def test_rejects_empty_repository_or_non_positive_freshness(self) -> None:
        with self.assertRaises(ValueError):
            OverviewCollector(repository="  ")
        with self.assertRaises(ValueError):
            OverviewCollector(freshness_max_age_seconds=0)


if __name__ == "__main__":
    unittest.main()
