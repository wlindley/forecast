"""Boundary unit tests for `status_page.models`."""
from __future__ import annotations

import math
import unittest
from datetime import datetime, timedelta, timezone
from typing import Any

from status_page.models import (
    SCHEMA_VERSION,
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionStatus,
    compute_content_hash,
    format_iso_utc,
    parse_iso_utc,
    validate_section_id,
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
        bad_values: tuple[Any, ...] = ({"x": math.nan}, {"x": math.inf}, {"x": {1, 2}}, {1: "int-key"})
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


if __name__ == "__main__":
    unittest.main()
