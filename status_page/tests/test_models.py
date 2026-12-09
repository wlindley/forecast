"""Boundary unit tests for `status_page.models`."""
from __future__ import annotations

import math
import unittest
from datetime import datetime, timedelta, timezone
from typing import Any

from forecast_common.clock import format_iso_utc, parse_iso_utc
from status_page.codecs import compute_content_hash, validate_section_id
from status_page.models import (
    SCHEMA_VERSION,
    GitMetadata,
    HistoryPoint,
    ManifestEntry,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
    SiteManifest,
)

T0 = datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc)
FULL_SHA = "a" * 40


class ValidationAndHashTest(unittest.TestCase):
    def test_validate_section_id_accepts_slug_and_rejects_unsafe_values(self) -> None:
        self.assertEqual(validate_section_id("overview"), "overview")
        self.assertEqual(validate_section_id("active_model-2"), "active_model-2")
        for bad in ("", "../etc", "a/b", "Overview", "1bad", "a" * 65, "has space"):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                validate_section_id(bad)

    def test_iso_utc_round_trip_and_naive_rejection(self) -> None:
        offset_dt = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone(timedelta(hours=-8)))
        self.assertEqual(format_iso_utc(offset_dt), "2026-12-08T11:00:00Z")
        self.assertEqual(parse_iso_utc("2026-12-08T11:00:00Z", "ts"), T0)
        self.assertEqual(parse_iso_utc("2026-12-08T03:00:00-08:00", "ts"), T0)
        for bad in ("", "2026-12-08T11:00:00", "not-a-date"):
            with self.assertRaises(ValueError):
                parse_iso_utc(bad, "ts")

    def test_content_hash_is_order_independent_and_rejects_non_finite_json(self) -> None:
        h1 = compute_content_hash({"b": 2, "a": [1, {"y": True, "x": None}]})
        h2 = compute_content_hash({"a": [1, {"x": None, "y": True}], "b": 2})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)
        bad_values: tuple[Any, ...] = ({"x": math.nan}, {"x": math.inf}, {"x": {1, 2}}, {1: "int-key"}, ["not-object"])
        for bad in bad_values:
            with self.assertRaises(ValueError):
                compute_content_hash(bad)


class GitAndHistoryModelTest(unittest.TestCase):
    def test_git_metadata_validates_sha_and_commit_time(self) -> None:
        meta = GitMetadata(sha=FULL_SHA, short_sha="a" * 7, commit_time=T0)
        self.assertEqual(meta.short_sha, "aaaaaaa")
        self.assertEqual(GitMetadata.from_dict(meta.to_dict()), meta)
        with self.assertRaises(ValueError):
            GitMetadata(sha="not-hex!", short_sha="not-hex", commit_time=T0)
        with self.assertRaises(ValueError):
            GitMetadata(sha=FULL_SHA, short_sha="bbbbbbb", commit_time=T0)
        with self.assertRaises(ValueError):
            GitMetadata(sha=FULL_SHA, short_sha="a" * 7, commit_time=datetime(2026, 12, 8))

    def test_history_point_is_immutable_and_round_trips(self) -> None:
        raw: dict[str, Any] = {"passed": 10, "nested": {"rate": 0.99}, "tags": ["ci"]}
        point = HistoryPoint(point_id="p1", timestamp=T0, metrics=raw)
        raw["passed"] = 0
        raw["nested"]["rate"] = 0.0
        self.assertEqual(point.metrics["passed"], 10)
        self.assertEqual(point.metrics["nested"]["rate"], 0.99)
        mutable_view: Any = point.metrics
        with self.assertRaises(TypeError):
            mutable_view["passed"] = 99
        self.assertEqual(HistoryPoint.from_dict(point.to_dict()), point)
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(SectionStatus.OK.value, "ok")
        self.assertEqual(SectionCategory.OPS.value, "ops")

    def test_history_point_rejects_empty_id_naive_ts_or_bad_metrics(self) -> None:
        with self.assertRaises(ValueError):
            HistoryPoint(point_id=" ", timestamp=T0, metrics={})
        with self.assertRaises(ValueError):
            HistoryPoint(point_id="p1", timestamp=datetime(2026, 12, 8), metrics={})
        with self.assertRaises(ValueError):
            HistoryPoint(point_id="p1", timestamp=T0, metrics={"bad": float("nan")})


class SnapshotAndManifestModelTest(unittest.TestCase):
    def _make_snapshot(self, payload: dict[str, Any] | None = None) -> SectionSnapshot:
        return SectionSnapshot(
            section_id="overview",
            category=SectionCategory.OVERVIEW,
            title="System Overview",
            generated_at=T0,
            status=SectionStatus.OK,
            summary="All systems nominal",
            payload=payload if payload is not None else {"a": 1, "b": 2},
            history=(HistoryPoint(point_id="b1", timestamp=T0, metrics={"ok": 1}),),
            freshness_max_age_seconds=3600,
        )

    def test_snapshot_derived_properties_hash_stability_and_round_trip(self) -> None:
        snap_a = self._make_snapshot({"a": 1, "b": {"x": True, "y": False}})
        snap_b = self._make_snapshot({"b": {"y": False, "x": True}, "a": 1})
        self.assertEqual(snap_a.data_path, "data/sections/overview.json")
        self.assertEqual(snap_a.content_hash, snap_b.content_hash)
        self.assertEqual(SectionSnapshot.from_dict(snap_a.to_dict()), snap_a)
        entry = snap_a.to_manifest_entry()
        self.assertEqual(entry.content_hash, snap_a.content_hash)
        self.assertEqual(entry.data_path, snap_a.data_path)
        self.assertEqual(ManifestEntry.from_dict(entry.to_dict()), entry)

    def _base_snapshot_kwargs(self) -> dict[str, Any]:
        return {
            "section_id": "overview",
            "category": SectionCategory.OVERVIEW,
            "title": "Overview",
            "generated_at": T0,
            "status": SectionStatus.OK,
            "summary": "ok",
            "payload": {},
        }

    def test_snapshot_rejects_invalid_fields(self) -> None:
        base = self._base_snapshot_kwargs()
        for overrides in ({"freshness_max_age_seconds": 0}, {"title": " "}, {"schema_version": 0}):
            with self.assertRaises(ValueError):
                SectionSnapshot(**{**base, **overrides})

    def test_manifest_entry_validates_data_path_and_hash(self) -> None:
        valid_hash = "0" * 64
        with self.assertRaises(ValueError):
            ManifestEntry(
                section_id="overview",
                category=SectionCategory.OVERVIEW,
                title="Overview",
                status=SectionStatus.OK,
                updated_at=T0,
                data_path="data/sections/other.json",
                content_hash=valid_hash,
                summary="ok",
            )
        with self.assertRaises(ValueError):
            ManifestEntry(
                section_id="overview",
                category=SectionCategory.OVERVIEW,
                title="Overview",
                status=SectionStatus.OK,
                updated_at=T0,
                data_path="data/sections/overview.json",
                content_hash="short",
                summary="ok",
            )

    def test_site_manifest_round_trip_and_duplicate_section_rejection(self) -> None:
        entry = self._make_snapshot().to_manifest_entry()
        git = GitMetadata(sha=FULL_SHA, short_sha="a" * 7, commit_time=T0)
        manifest = SiteManifest(
            app_version="abc1234",
            generated_at=T0,
            trigger="push",
            git=git,
            sections=(entry,),
        )
        self.assertEqual(SiteManifest.from_dict(manifest.to_dict()), manifest)
        with self.assertRaises(ValueError):
            SiteManifest(
                app_version="abc1234",
                generated_at=T0,
                trigger="push",
                git=git,
                sections=(entry, entry),
            )
        with self.assertRaises(ValueError):
            SiteManifest(app_version="", generated_at=T0, trigger="push", git=git, sections=())

    def test_rejects_invalid_types_and_non_list_collections(self) -> None:
        snap = self._make_snapshot()
        git = GitMetadata(sha=FULL_SHA, short_sha="a" * 7, commit_time=T0)
        manifest = SiteManifest("v1", T0, "push", git, (snap.to_manifest_entry(),))
        with self.assertRaises(ValueError):
            SectionSnapshot.from_dict({**snap.to_dict(), "history": "not-a-list"})
        with self.assertRaises(ValueError):
            SiteManifest.from_dict({**manifest.to_dict(), "sections": "not-a-list"})
        any_str: Any = "bad"
        any_int: Any = 123
        base = self._base_snapshot_kwargs()
        for overrides in (
            {"category": any_str},
            {"status": any_str},
            {"summary": any_int},
            {"payload": any_str},
            {"history": (any_str,)},
        ):
            with self.assertRaises(ValueError):
                SectionSnapshot(**{**base, **overrides})
        with self.assertRaises(ValueError):
            SiteManifest(app_version="v1", generated_at=T0, trigger="push", git=any_str, sections=())
        with self.assertRaises(ValueError):
            SiteManifest(app_version="v1", generated_at=T0, trigger="push", git=git, sections=(any_str,))


if __name__ == "__main__":
    unittest.main()
