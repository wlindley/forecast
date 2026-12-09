"""Unit tests for versioned BARS rubrics and SHA-256 hash pinning."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from code_review.models import DIMENSION_IDS
from code_review.rubrics import (
    DEFAULT_RUBRIC_PATH,
    PINNED_RUBRIC_SHA256,
    PINNED_RUBRIC_VERSION,
    load_default_rubric,
    load_rubric,
)


class RubricsTest(unittest.TestCase):
    def test_default_rubric_matches_pinned_version_hash_and_anchors(self) -> None:
        rubric = load_default_rubric()
        self.assertEqual(rubric.version, PINNED_RUBRIC_VERSION)
        self.assertEqual(rubric.sha256, PINNED_RUBRIC_SHA256)
        self.assertEqual(len(rubric.short_hash), 12)
        self.assertEqual(tuple(d.id for d in rubric.dimensions), DIMENSION_IDS)
        self.assertEqual(rubric.dimension("d1_module_depth").label_for(5), "Deep")
        self.assertEqual(rubric.dimension("d1_module_depth").label_for(1), "Shallow")
        self.assertEqual(rubric.dimension("d3_test_discipline").label_for(None), "Untested")
        self.assertTrue(any("NOT quality" in r for r in rubric.anti_verbosity_rules))

    def test_rubric_rejects_bad_semver_missing_anchors_and_immutability(self) -> None:
        rubric = load_default_rubric()
        with self.assertRaises(TypeError):
            rubric.dimension("d1_module_depth").anchor_labels["1"] = "Mutated"  # type: ignore[index]
        with self.assertRaises(ValueError):
            rubric.dimension("d1_module_depth").label_for(0)

        raw = json.loads(DEFAULT_RUBRIC_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            bad_semver = Path(tmp) / "bad_semver.json"
            bad_semver.write_text(json.dumps({**raw, "rubricVersion": "v1"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_rubric(bad_semver)

            tampered = Path(tmp) / "tampered.json"
            tampered_raw = {**raw, "antiVerbosityRules": ["changed rule"]}
            tampered.write_text(json.dumps(tampered_raw), encoding="utf-8")
            loaded = load_rubric(tampered)
            self.assertNotEqual(loaded.sha256, PINNED_RUBRIC_SHA256)


if __name__ == "__main__":
    unittest.main()
