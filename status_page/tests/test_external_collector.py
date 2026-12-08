"""Boundary unit tests for `ExternalSnapshotCollector`."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from status_page.collectors.base import CollectionContext
from status_page.collectors.external import ExternalSnapshotCollector
from status_page.history_store import FileSystemHistoryStore, HistoryStore
from status_page.models import (
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)
from status_page.tests.fakes import InMemoryHistoryStore

_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
_SHORT = "a1b2c3d"
_T0 = datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)


def _ctx(store: HistoryStore, now: datetime) -> CollectionContext:
    return CollectionContext(
        repo_dir=Path("/tmp/fake-repo"),
        generated_at=now,
        trigger="schedule",
        app_version="0.1.0",
        git=GitMetadata(sha=_SHA, short_sha=_SHORT, commit_time=_T0),
        history_store=store,
    )


def _collector(max_age: int = 3600) -> ExternalSnapshotCollector:
    return ExternalSnapshotCollector(
        section_id="ops_harness",
        category=SectionCategory.OPS,
        title="Ops & Harness",
        description="Issue-agent turnaround and token spend.",
        freshness_max_age_seconds=max_age,
    )


class ExternalSnapshotCollectorTest(unittest.TestCase):
    def test_missing_snapshot_emits_pending(self) -> None:
        store = InMemoryHistoryStore()
        result = _collector().collect(_ctx(store, _T0))

        self.assertFalse(result.persist_latest)
        self.assertIsNone(result.history_point)
        self.assertEqual(result.snapshot.status, SectionStatus.PENDING)
        self.assertEqual(result.snapshot.generated_at, _T0)
        self.assertTrue(result.snapshot.payload["awaitingFirstSnapshot"])

    def test_fresh_snapshot_emits_ok_and_preserves_source_timestamp_and_history(self) -> None:
        store = InMemoryHistoryStore()
        snap = SectionSnapshot(
            section_id="ops_harness",
            category=SectionCategory.OPS,
            title="Old Title",
            generated_at=_T0,
            status=SectionStatus.OK,
            summary="12 runs, $1.42 token spend",
            payload={"tokenSpendUsd": 1.42},
        )
        pt = HistoryPoint("2026-12-08", _T0, {"tokenSpendUsd": 1.42})
        store.save_latest(snap)
        store.append_history("ops_harness", pt)

        result = _collector(max_age=3600).collect(_ctx(store, _T0 + timedelta(seconds=1800)))

        self.assertEqual(result.snapshot.status, SectionStatus.OK)
        self.assertEqual(result.snapshot.title, "Ops & Harness")
        self.assertEqual(result.snapshot.generated_at, _T0)
        self.assertEqual(result.snapshot.summary, "12 runs, $1.42 token spend")
        self.assertEqual(result.snapshot.payload["tokenSpendUsd"], 1.42)
        self.assertEqual(result.snapshot.history, (pt,))

    def test_expired_snapshot_emits_stale(self) -> None:
        store = InMemoryHistoryStore()
        snap = SectionSnapshot(
            section_id="ops_harness",
            category=SectionCategory.OPS,
            title="Ops & Harness",
            generated_at=_T0,
            status=SectionStatus.OK,
            summary="12 runs",
            payload={"runs": 12},
        )
        store.save_latest(snap)

        result = _collector(max_age=3600).collect(_ctx(store, _T0 + timedelta(seconds=7200)))

        self.assertEqual(result.snapshot.status, SectionStatus.STALE)
        self.assertEqual(result.snapshot.generated_at, _T0)
        self.assertIn("stale", result.snapshot.summary.lower())
        self.assertIn("12 runs", result.snapshot.summary)

    def test_preserves_producer_error_and_handles_future_skew(self) -> None:
        store = InMemoryHistoryStore()
        err_snap = SectionSnapshot(
            section_id="ops_harness",
            category=SectionCategory.OPS,
            title="Ops & Harness",
            generated_at=_T0,
            status=SectionStatus.ERROR,
            summary="upstream timeout",
            payload={"error": "timeout"},
        )
        store.save_latest(err_snap)
        res_err = _collector(max_age=60).collect(_ctx(store, _T0 + timedelta(hours=5)))
        self.assertEqual(res_err.snapshot.status, SectionStatus.ERROR)

        future_snap = SectionSnapshot(
            section_id="ops_harness",
            category=SectionCategory.OPS,
            title="Ops & Harness",
            generated_at=_T0 + timedelta(seconds=30),
            status=SectionStatus.OK,
            summary="fresh",
            payload={"ok": True},
        )
        store.save_latest(future_snap)
        res_future = _collector(max_age=60).collect(_ctx(store, _T0))
        self.assertEqual(res_future.snapshot.status, SectionStatus.OK)

    def test_corrupt_snapshot_on_disk_emits_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "snapshots" / "ops_harness" / "latest.json"
            bad.parent.mkdir(parents=True, exist_ok=True)
            bad.write_text("{corrupt-json", encoding="utf-8")
            store = FileSystemHistoryStore(root)

            result = _collector().collect(_ctx(store, _T0))

            self.assertEqual(result.snapshot.status, SectionStatus.ERROR)
            self.assertEqual(result.snapshot.generated_at, _T0)
            self.assertIn("Corrupt snapshot", result.snapshot.summary)
            self.assertEqual(result.snapshot.payload["errorType"], "HistoryStoreError")


if __name__ == "__main__":
    unittest.main()
