"""Boundary tests for `issue_agent.conflict_check`."""
from __future__ import annotations

import unittest

from issue_agent.conflict_check import (
    ConflictHunk,
    has_conflict_markers,
    is_trivial_hunk,
    is_trivial_single_line_merge,
    parse_diff3,
)

M15_L = "<" * 15
M15_B = "|" * 15
M15_E = "=" * 15
M15_R = ">" * 15


def make_diff3_block(ours: str, base: str, theirs: str) -> str:
    return (
        f"{M15_L} ours\n{ours}"
        f"{M15_B} base\n{base}"
        f"{M15_E}\n{theirs}"
        f"{M15_R} theirs\n"
    )


class ParseDiff3Test(unittest.TestCase):
    def test_parses_single_and_multi_hunk_files(self) -> None:
        text = (
            "head\n"
            + make_diff3_block("a\n", "", "b\n")
            + "mid\n"
            + make_diff3_block("x = 1\n", "x = 0\n", "x = 2\n")
            + "tail\n"
        )
        parsed = parse_diff3(text)
        assert parsed is not None
        self.assertEqual(parsed.clean_segments, (("head\n",), ("mid\n",), ("tail\n",)))
        self.assertEqual(
            parsed.hunks,
            (
                ConflictHunk(base=(), ours=("a\n",), theirs=("b\n",)),
                ConflictHunk(base=("x = 0\n",), ours=("x = 1\n",), theirs=("x = 2\n",)),
            ),
        )

    def test_15_char_markers_preserve_literal_7_char_markers_inside_hunk(self) -> None:
        text = (
            "before\n"
            + make_diff3_block("<<<<<<< literal\n", "", ">>>>>>> literal\n")
            + "after\n"
        )
        parsed = parse_diff3(text)
        assert parsed is not None
        self.assertEqual(len(parsed.hunks), 1)
        self.assertEqual(parsed.hunks[0].ours, ("<<<<<<< literal\n",))
        self.assertEqual(parsed.hunks[0].theirs, (">>>>>>> literal\n",))

    def test_malformed_or_nested_markers_fail_closed(self) -> None:
        cases = [
            f"{M15_L} ours\na\n{M15_E}\nb\n{M15_R} theirs\n",  # missing base marker
            f"{M15_L} ours\na\n{M15_B} base\n{M15_E}\nb\n",  # unclosed hunk
            f"{M15_E}\n",  # stray separator
            f"{M15_R} theirs\n",  # stray closing marker
            f"{M15_L} ours\n{M15_L} nested\n{M15_B} base\n{M15_E}\n{M15_R} theirs\n",
        ]
        for bad in cases:
            with self.subTest(bad=bad):
                self.assertIsNone(parse_diff3(bad))

    def test_has_conflict_markers_detects_7_and_15_char_markers(self) -> None:
        self.assertTrue(has_conflict_markers("ok\n<<<<<<< HEAD\nx\n"))
        self.assertTrue(has_conflict_markers("ok\n=======\nx\n"))
        self.assertTrue(has_conflict_markers("ok\n>>>>>>> origin/main\n"))
        self.assertTrue(has_conflict_markers(f"ok\n{M15_L} ours\n"))
        self.assertFalse(has_conflict_markers("# ======= section header\nmsg = '<<<<<<<'\n"))


class TrivialMergeRulesTest(unittest.TestCase):
    def test_both_sides_insert_lines_allows_either_order_or_sorted(self) -> None:
        base: tuple[str, ...] = ()
        ours = ("import b\n", "import d\n")
        theirs = ("import a\n", "import c\n")
        self.assertTrue(is_trivial_hunk(base, ours, theirs, ours + theirs))
        self.assertTrue(is_trivial_hunk(base, ours, theirs, theirs + ours))
        self.assertTrue(
            is_trivial_hunk(base, ours, theirs, ("import a\n", "import b\n", "import c\n", "import d\n"))
        )
        self.assertFalse(is_trivial_hunk(base, ours, theirs, ("import a\n", "import b\n", "import c\n")))
        self.assertFalse(
            is_trivial_hunk(base, ours, theirs, ("import a\n", "import b\n", "import c\n", "import d\n", "import e\n"))
        )

    def test_single_sided_edit_plus_other_sided_insert_and_identical_dedup(self) -> None:
        base = ("x = 1\n", "y = 2\n")
        ours = ("a = 0\n", "x = 1\n", "y = 20\n")
        theirs = ("x = 10\n", "y = 20\n")
        self.assertTrue(is_trivial_hunk(base, ours, theirs, ("a = 0\n", "x = 10\n", "y = 20\n")))
        self.assertFalse(is_trivial_hunk(base, ours, theirs, ("a = 0\n", "x = 10\n", "y = 20\n", "y = 20\n")))

    def test_single_line_disjoint_token_merges_pass(self) -> None:
        self.assertTrue(
            is_trivial_single_line_merge(
                "from m import a, b\n",
                "from m import a, b, c\n",
                "from m import a, b, d\n",
                "from m import a, b, c, d\n",
            )
        )
        self.assertTrue(
            is_trivial_single_line_merge(
                "from m import a, b\n",
                "from m import a, b, c\n",
                "from m import a, b, d\n",
                "from m import a, b, d, c\n",
            )
        )
        self.assertTrue(
            is_trivial_single_line_merge(
                "def f(x):\n",
                "def f(x: int):\n",
                "def f(x) -> int:\n",
                "def f(x: int) -> int:\n",
            )
        )

    def test_single_line_rejects_conflicting_value_or_indentation_or_invented_tokens(self) -> None:
        self.assertFalse(
            is_trivial_single_line_merge("timeout = 30\n", "timeout = 60\n", "timeout = 120\n", "timeout = 60\n")
        )
        self.assertFalse(
            is_trivial_single_line_merge("timeout = 30\n", "timeout = 60\n", "timeout = 120\n", "timeout = 90\n")
        )
        self.assertFalse(
            is_trivial_single_line_merge("  def f(x):\n", "  def f(x: int):\n", "  def f(x) -> int:\n", "    def f(x: int) -> int:\n")
        )
        self.assertFalse(
            is_trivial_single_line_merge("foo(1)\n", "foo(1, a=1)\n", "foo(1, b=2)\n", "foo(1, a=1, b=2, c=3)\n")
        )



if __name__ == "__main__":
    unittest.main()
