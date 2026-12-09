"""Unit tests for prompt construction, JSON schemas, and quote grounding validation."""
from __future__ import annotations

import unittest

from code_review.models import STRUCTURE_DIMENSIONS, TEST_DIMENSIONS, Polarity
from code_review.prompts import build_retry_prompt, compute_prompt_hash, number_lines, schema_for_dimensions
from code_review.rubrics import load_default_rubric
from code_review.validator import validate_judge_output

_SAMPLE_SRC = "class Store:\n    def load(self, key: str) -> int:\n        return len(key)\n"


class PromptsAndValidatorTest(unittest.TestCase):
    def test_schemas_require_findings_before_level_and_hash_is_stable(self) -> None:
        rubric = load_default_rubric()
        schema_a = schema_for_dimensions(STRUCTURE_DIMENSIONS)
        d1 = schema_a["properties"]["d1_module_depth"]
        self.assertEqual(d1["required"], ["findings", "level"])
        self.assertEqual(d1["properties"]["findings"]["maxItems"], 3)
        self.assertEqual(compute_prompt_hash(rubric), compute_prompt_hash(rubric))
        self.assertEqual(number_lines("a\nb"), "L1: a\nL2: b")
        retry = build_retry_prompt("BASE", ["quote mismatch"])
        self.assertIn("quote mismatch", retry)

    def test_grounding_accepts_exact_and_dedented_multiline_quotes(self) -> None:
        rubric = load_default_rubric()
        payload = {
            "d3_test_discipline": {
                "findings": [
                    {
                        "path": "pkg/store.py", "startLine": 2, "endLine": 3,
                        "quote": "def load(self, key: str) -> int:\n    return len(key)",
                        "claim": "Clean typed boundary.", "polarity": "strength",
                    }
                ],
                "level": 4,
            }
        }
        out = validate_judge_output(payload, TEST_DIMENSIONS, rubric, {"pkg/store.py": _SAMPLE_SRC})
        self.assertFalse(out.has_ungrounded)
        self.assertEqual(out.grounded_citations, 1)
        self.assertEqual(out.total_citations, 1)
        score = out.scores["d3_test_discipline"]
        self.assertEqual(score.level, 4)
        self.assertEqual(score.anchor_label, "Resilient")
        self.assertEqual(score.findings[0].polarity, Polarity.STRENGTH)

    def test_grounding_rejects_mismatch_bounds_traversal_and_caps_at_three(self) -> None:
        rubric = load_default_rubric()
        good = {"path": "pkg/store.py", "startLine": 1, "endLine": 1, "quote": "class Store:", "claim": "ok", "polarity": "strength"}
        bad_quote = {**good, "quote": "class Fabricated:"}
        bad_range = {**good, "startLine": 1, "endLine": 99}
        bad_path = {**good, "path": "other/secret.py"}
        out = validate_judge_output(
            {"d3_test_discipline": {"findings": [good, bad_quote, bad_range, bad_path], "level": 2}},
            TEST_DIMENSIONS, rubric, {"pkg/store.py": _SAMPLE_SRC},
        )
        self.assertTrue(out.has_ungrounded)
        self.assertEqual(out.grounded_citations, 1)
        self.assertEqual(out.total_citations, 3)
        self.assertEqual(len(out.scores["d3_test_discipline"].findings), 1)
        self.assertTrue(any("max is 3" in e for e in out.errors))
        self.assertTrue(any("quote mismatch" in e for e in out.errors))
        self.assertTrue(any("exceeds" in e for e in out.errors))
        out_disallowed = validate_judge_output(
            {"d3_test_discipline": {"findings": [bad_path], "level": 3}},
            TEST_DIMENSIONS, rubric, {"pkg/store.py": _SAMPLE_SRC},
        )
        self.assertEqual(out_disallowed.grounded_citations, 0)
        self.assertTrue(any("not in allowed files" in e for e in out_disallowed.errors))
        with self.assertRaises(ValueError):
            validate_judge_output({"d3_test_discipline": {"findings": [], "level": 9}}, TEST_DIMENSIONS, rubric, {"pkg/store.py": _SAMPLE_SRC})

if __name__ == "__main__":
    unittest.main()
