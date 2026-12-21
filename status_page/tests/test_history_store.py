from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from status_page.history_store import (
    FileSystemHistoryStore,
    HistoryStoreError,
    merge_history_points,
    sync_history_dir,
)
from status_page.models import (
    SCHEMA_VERSION,
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)
from status_page.tests.fakes import InMemoryHistoryStore

T0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)
T1 = datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc)
T2 = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


def _snapshot(
    section_id: str = "overview",
    *,
    generated_at: datetime = T1,
    summary: str = "healthy",
) -> SectionSnapshot:
    return SectionSnapshot(
        section_id=section_id,
        category=SectionCategory.OVERVIEW,
        title="Overview",
        generated_at=generated_at,
        status=SectionStatus.OK,
        summary=summary,
        payload={"builds": 3},
    )


class FileSystemHistoryStoreTest(unittest.TestCase):
    def test_missing_directory_returns_empty_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileSystemHistoryStore(Path(tmp) / "does-not-exist")
            self.assertIsNone(store.load_latest("overview"))
            self.assertEqual(store.load_history("overview"), ())

    def test_save_and_load_latest_round_trip_and_atomic_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "history"
            store = FileSystemHistoryStore(root)
            snap = _snapshot("overview")
            store.save_latest(snap)

            self.assertEqual(store.root, root)
            self.assertEqual(store.load_latest("overview"), snap)
            section_dir = root / "snapshots" / "overview"
            self.assertEqual([p.name for p in section_dir.iterdir()], ["latest.json"])

    def test_append_history_deduplicates_by_point_id_and_sorts_chronologically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileSystemHistoryStore(Path(tmp))
            p_late = HistoryPoint(point_id="p2", timestamp=T2, metrics={"n": 2})
            p_early = HistoryPoint(point_id="p1", timestamp=T0, metrics={"n": 1})
            p_dup = HistoryPoint(point_id="p2", timestamp=T1, metrics={"n": 999})

            self.assertTrue(store.append_history("overview", p_late))
            self.assertTrue(store.append_history("overview", p_early))
            self.assertFalse(store.append_history("overview", p_dup))

            loaded = store.load_history("overview")
            self.assertEqual(loaded, (p_early, p_late))

    def test_write_meta_writes_canonical_schema_version_and_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "history"
            store = FileSystemHistoryStore(root)
            store.write_meta(T1)
            raw = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(raw, {"schemaVersion": SCHEMA_VERSION, "updatedAt": "2026-12-08T11:00:00Z"})

    def test_rejects_corrupted_jsonl_and_latest_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = FileSystemHistoryStore(root)
            sec_dir = root / "snapshots" / "overview"
            sec_dir.mkdir(parents=True)
            (sec_dir / "history.jsonl").write_text("{bad json\n", encoding="utf-8")
            with self.assertRaises(HistoryStoreError):
                store.load_history("overview")

            (sec_dir / "latest.json").write_text("not json", encoding="utf-8")
            with self.assertRaises(HistoryStoreError):
                store.load_latest("overview")

            (sec_dir / "latest.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(HistoryStoreError):
                store.load_latest("overview")

            (sec_dir / "history.jsonl").write_text("\n[]\n", encoding="utf-8")
            with self.assertRaises(HistoryStoreError):
                store.load_history("overview")

    def test_rejects_mismatched_section_id_in_latest_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = FileSystemHistoryStore(root)
            other_snap = _snapshot("code_quality")
            sec_dir = root / "snapshots" / "overview"
            sec_dir.mkdir(parents=True)
            (sec_dir / "latest.json").write_text(json.dumps(other_snap.to_dict()), encoding="utf-8")
            with self.assertRaises(HistoryStoreError):
                store.load_latest("overview")

    def test_rejects_path_traversal_section_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileSystemHistoryStore(Path(tmp))
            for bad in ("../escape", "a/b", "UPPER"):
                with self.assertRaises(ValueError):
                    store.load_latest(bad)
                with self.assertRaises(ValueError):
                    store.load_history(bad)
                with self.assertRaises(ValueError):
                    store.append_history(bad, HistoryPoint("p1", T0, {}))


class InMemoryHistoryStoreTest(unittest.TestCase):
    def test_matches_filesystem_store_contract(self) -> None:
        store = InMemoryHistoryStore()
        self.assertIsNone(store.load_latest("overview"))
        snap = _snapshot("overview")
        store.save_latest(snap)
        self.assertEqual(store.load_latest("overview"), snap)
        p2 = HistoryPoint("p2", T2, {"v": 2})
        p1 = HistoryPoint("p1", T0, {"v": 1})
        self.assertTrue(store.append_history("overview", p2))
        self.assertTrue(store.append_history("overview", p1))
        self.assertFalse(store.append_history("overview", p2))
        self.assertEqual(store.load_history("overview"), (p1, p2))
        store.write_meta(T1)
        self.assertEqual(store.meta_updated_at, T1)


class MergeAndSyncHistoryTest(unittest.TestCase):
    def test_merge_history_points_deduplicates_and_orders_deterministically(self) -> None:
        p1 = HistoryPoint("p1", T0, {"v": 1})
        p2_old = HistoryPoint("p2", T2, {"v": 2})
        p2_new = HistoryPoint("p2", T2, {"v": 99})
        p3 = HistoryPoint("p3", T1, {"v": 3})

        kept = merge_history_points((p2_old,), (p1, p2_new, p3))
        self.assertEqual(kept, (p1, p3, p2_old))
        overridden = merge_history_points((p2_old,), (p1, p2_new, p3), prefer_incoming=True)
        self.assertEqual(overridden, (p1, p3, p2_new))

    def test_sync_history_dir_merges_jsonl_skips_git_and_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src_store = FileSystemHistoryStore(src)
            dst_store = FileSystemHistoryStore(dst)
            p1 = HistoryPoint("p1", T0, {"n": 1})
            p2 = HistoryPoint("p2", T1, {"n": 2})
            p3 = HistoryPoint("p3", T2, {"n": 3})
            dst_store.append_history("overview", p1)
            dst_store.append_history("overview", p2)
            dst_store.save_latest(_snapshot("active_model"))

            src_store.append_history("overview", p1)
            src_store.append_history("overview", p3)
            src_store.write_meta(T2)
            (src / ".git").mkdir()
            (src / ".git" / "HEAD").write_text("ref: refs/heads/status-data\n", encoding="utf-8")

            count = sync_history_dir(src, dst)
            self.assertEqual(count, 2)
            self.assertEqual(dst_store.load_history("overview"), (p1, p2, p3))
            self.assertIsNotNone(dst_store.load_latest("active_model"))
            self.assertFalse((dst / ".git").exists())

            with self.assertRaises(HistoryStoreError):
                sync_history_dir(Path(tmp) / "missing", dst)

    def test_sync_history_dir_preserves_newer_latest_and_meta_while_merging_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src_store, dst_store = FileSystemHistoryStore(src), FileSystemHistoryStore(dst)
            p1 = HistoryPoint("p1", T0, {"n": 1})
            p2 = HistoryPoint("p2", T1, {"n": 2})
            p3 = HistoryPoint("p3", T2, {"n": 3})

            dst_store.save_latest(_snapshot("pipeline_health", generated_at=T2, summary="fresh"))
            dst_store.append_history("pipeline_health", p1)
            dst_store.append_history("pipeline_health", p2)
            dst_store.write_meta(T2)

            src_store.save_latest(_snapshot("pipeline_health", generated_at=T1, summary="stale"))
            src_store.append_history("pipeline_health", p1)
            src_store.append_history("pipeline_health", p3)
            src_store.write_meta(T1)

            count = sync_history_dir(src, dst)
            self.assertEqual(count, 1)
            latest = dst_store.load_latest("pipeline_health")
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.generated_at, T2)
            self.assertEqual(latest.summary, "fresh")
            self.assertEqual(dst_store.load_history("pipeline_health"), (p1, p2, p3))
            meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["updatedAt"], "2026-12-08T12:00:00Z")

    def test_sync_history_dir_updates_latest_and_meta_when_incoming_is_newer_or_equal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src_store, dst_store = FileSystemHistoryStore(src), FileSystemHistoryStore(dst)

            dst_store.save_latest(_snapshot("overview", generated_at=T1, summary="old"))
            dst_store.write_meta(T1)
            src_store.save_latest(_snapshot("overview", generated_at=T1, summary="equal-ts-updated"))
            src_store.write_meta(T1)

            self.assertEqual(sync_history_dir(src, dst), 2)
            equal_latest = dst_store.load_latest("overview")
            self.assertIsNotNone(equal_latest)
            assert equal_latest is not None
            self.assertEqual(equal_latest.summary, "equal-ts-updated")

            src_store.save_latest(_snapshot("overview", generated_at=T2, summary="newer"))
            src_store.write_meta(T2)
            self.assertEqual(sync_history_dir(src, dst), 2)
            newer_latest = dst_store.load_latest("overview")
            self.assertIsNotNone(newer_latest)
            assert newer_latest is not None
            self.assertEqual(newer_latest.generated_at, T2)
            self.assertEqual(newer_latest.summary, "newer")
            meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["updatedAt"], "2026-12-08T12:00:00Z")

    def test_sync_history_dir_handles_fractional_seconds_and_malformed_dst_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src_store, dst_store = FileSystemHistoryStore(src), FileSystemHistoryStore(dst)
            t_frac = datetime(2026, 12, 8, 11, 0, 0, 500000, tzinfo=timezone.utc)

            dst_store.save_latest(_snapshot("pipeline_health", generated_at=t_frac, summary="frac-newer"))
            src_store.save_latest(_snapshot("pipeline_health", generated_at=T1, summary="whole-older"))
            self.assertEqual(sync_history_dir(src, dst), 0)
            kept = dst_store.load_latest("pipeline_health")
            self.assertIsNotNone(kept)
            assert kept is not None
            self.assertEqual(kept.summary, "frac-newer")

            (dst / "snapshots" / "overview").mkdir(parents=True, exist_ok=True)
            (dst / "snapshots" / "overview" / "latest.json").write_text('{"sectionId":"overview"}\n', encoding="utf-8")
            src_store.save_latest(_snapshot("overview", generated_at=T1, summary="valid"))
            self.assertEqual(sync_history_dir(src, dst), 1)
            repaired = dst_store.load_latest("overview")
            self.assertIsNotNone(repaired)
            assert repaired is not None
            self.assertEqual(repaired.summary, "valid")

    def test_trace_shard_roundtrip_and_history_only_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            src_store, dst_store = FileSystemHistoryStore(src), FileSystemHistoryStore(dst)
            fname = "active_model_1h--hp-12345678.json"
            self.assertIsNone(src_store.load_trace_raw(fname))
            src_store.save_trace_raw(fname, '{"ok":true}')
            self.assertEqual(src_store.load_trace_raw(fname), '{"ok":true}\n')
            src_store.save_latest(_snapshot("active_model", generated_at=T2, summary="live"))
            src_store.append_history("active_model", HistoryPoint("2026-12-08-active_model", T2, {"v": 1.0}))

            count = sync_history_dir(src, dst, history_only=True)
            self.assertEqual(count, 1)
            self.assertIsNone(dst_store.load_latest("active_model"))
            self.assertIsNone(dst_store.load_trace_raw(fname))
            self.assertEqual(len(dst_store.load_history("active_model")), 1)


if __name__ == "__main__":
    unittest.main()
