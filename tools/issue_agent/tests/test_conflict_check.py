from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from issue_agent.conflict_check import (
    ConflictHunk,
    Diff3File,
    MergeSnapshot,
    StructuralConflict,
    Verdict,
    has_conflict_markers,
    is_trivial_hunk,
    is_trivial_single_line_merge,
    parse_agent_verdict,
    parse_diff3,
    verify_trivial_merge,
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
            f"{M15_L} ours\na\n{M15_E}\nb\n{M15_R} theirs\n",
            f"{M15_L} ours\na\n{M15_B} base\n{M15_E}\nb\n",
            f"{M15_E}\n",
            f"{M15_R} theirs\n",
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


class VerifyTrivialMergeTest(unittest.TestCase):
    def _snapshot(
        self,
        diff3_text: str,
        *,
        clean_blobs: dict[str, tuple[str, str]] | None = None,
        structural: tuple[StructuralConflict, ...] = (),
    ) -> MergeSnapshot:
        parsed = parse_diff3(diff3_text)
        assert parsed is not None
        return MergeSnapshot(
            ours_sha="a" * 40,
            theirs_sha="b" * 40,
            base_sha="c" * 40,
            clean_blobs=clean_blobs or {"clean.py": ("100644", "1" * 40)},
            conflicted_paths=frozenset({"app.py"}),
            structural_conflicts=structural,
            diff3_files={"app.py": parsed},
        )

    def test_accepts_trivial_multi_hunk_resolution_with_repeated_blank_separator(self) -> None:
        diff3 = (
            "top\n"
            + make_diff3_block("a\n\n", "", "b\n")
            + "\n"
            + make_diff3_block("from m import x, y, z\n", "from m import x, y\n", "from m import x, y, w\n")
            + "end\n"
        )
        snap = self._snapshot(diff3)
        resolved = b"top\na\n\nb\n\nfrom m import x, y, z, w\nend\n"
        res = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": resolved},
        )
        self.assertTrue(res.is_trivial, res.reasons)
        self.assertEqual(res.reasons, ())

    def test_rejects_edits_outside_hunk_or_non_conflicted_file_changes(self) -> None:
        diff3 = "keep_me\n" + make_diff3_block("a\n", "", "b\n") + "end\n"
        snap = self._snapshot(diff3)
        r1 = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"changed_me\na\nb\nend\n"},
        )
        self.assertFalse(r1.is_trivial)
        r2 = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "9" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"keep_me\na\nb\nend\n"},
        )
        self.assertFalse(r2.is_trivial)
        r3 = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40), "new.py": ("100644", "3" * 40)},
            {"app.py": b"keep_me\na\nb\nend\n"},
        )
        self.assertFalse(r3.is_trivial)
        r4 = verify_trivial_merge(
            snap,
            {"app.py": ("100644", "2" * 40)},
            {"app.py": b"keep_me\na\nb\nend\n"},
        )
        self.assertFalse(r4.is_trivial)

    def test_rejects_structural_binary_and_leftover_marker_resolutions(self) -> None:
        diff3 = "top\n" + make_diff3_block("a\n", "", "b\n")
        snap_struct = self._snapshot(diff3, structural=(StructuralConflict("del.py", "delete/modify"),))
        res_struct = verify_trivial_merge(
            snap_struct,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"top\na\nb\n"},
        )
        self.assertFalse(res_struct.is_trivial)

        snap = self._snapshot(diff3)
        res_bin = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"top\x00a\nb\n"},
        )
        self.assertFalse(res_bin.is_trivial)

        res_mark = verify_trivial_merge(
            snap,
            {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"top\n<<<<<<< HEAD\na\n=======\nb\n>>>>>>> main\n"},
        )
        self.assertFalse(res_mark.is_trivial)

    def test_tier1_imports_json_allowlist_and_identical_add_add(self) -> None:
        imp_diff3 = parse_diff3(
            "from __future__ import annotations\n"
            + make_diff3_block(
                "from forecast_data.models import A, B\n",
                "from forecast_data.models import A\n",
                "from forecast_data.models import (\n    A,\n    C,\n)\n",
            )
        )
        assert imp_diff3 is not None
        snap_imp = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={}, conflicted_paths=frozenset({"forecast_data/__init__.py"}),
            structural_conflicts=(), diff3_files={"forecast_data/__init__.py": imp_diff3},
        )
        res_imp = verify_trivial_merge(
            snap_imp,
            {"forecast_data/__init__.py": ("100644", "2" * 40)},
            {"forecast_data/__init__.py": b"from __future__ import annotations\nfrom forecast_data.models import (\n    A,\n    B,\n    C,\n)\n"},
        )
        self.assertTrue(res_imp.is_trivial, res_imp.reasons)

        bad_py = verify_trivial_merge(
            snap_imp,
            {"forecast_data/__init__.py": ("100644", "2" * 40)},
            {"forecast_data/__init__.py": b"from __future__ import annotations\nfrom forecast_data.models import (\n    A,\n    B,\n    C,\n"},
        )
        self.assertFalse(bad_py.is_trivial)

        al_diff3 = parse_diff3(
            '{\n  "schemaVersion": 1,\n  "entries": [\n'
            + make_diff3_block(
                '    {"id": "a"},\n    {"id": "c"}\n',
                '    {"id": "a"},\n    {"id": "b"},\n    {"id": "c"}\n',
                '    {"id": "a"},\n    {"id": "b"}\n',
            )
            + "  ]\n}\n"
        )
        assert al_diff3 is not None
        snap_al = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={}, conflicted_paths=frozenset({"quality/contract/allowlist.json"}),
            structural_conflicts=(), diff3_files={"quality/contract/allowlist.json": al_diff3},
        )
        res_al_shrink = verify_trivial_merge(
            snap_al,
            {"quality/contract/allowlist.json": ("100644", "2" * 40)},
            {"quality/contract/allowlist.json": b'{\n  "schemaVersion": 1,\n  "entries": [\n    {"id": "a"}\n  ]\n}\n'},
        )
        self.assertTrue(res_al_shrink.is_trivial, res_al_shrink.reasons)

        res_al_add = verify_trivial_merge(
            snap_al,
            {"quality/contract/allowlist.json": ("100644", "2" * 40)},
            {"quality/contract/allowlist.json": b'{\n  "schemaVersion": 1,\n  "entries": [\n    {"id": "a"},\n    {"id": "new"}\n  ]\n}\n'},
        )
        self.assertFalse(res_al_add.is_trivial)

        snap_id = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={}, conflicted_paths=frozenset({"shared.py"}),
            structural_conflicts=(), diff3_files={},
            conflicted_modes={"shared.py": "100644"},
            identical_add_blobs={"shared.py": ("100644", "5" * 40)},
        )
        self.assertTrue(
            verify_trivial_merge(snap_id, {"shared.py": ("100644", "5" * 40)}, {"shared.py": b"X = 1\n"}).is_trivial
        )
        self.assertFalse(
            verify_trivial_merge(snap_id, {"shared.py": ("100644", "6" * 40)}, {"shared.py": b"X = 2\n"}).is_trivial
        )

    def test_red_line_paths_markdown_reflow_and_tier2_test_adaptation(self) -> None:
        md_diff3 = parse_diff3(make_diff3_block("Keep both\nsides safely.\n", "Keep both sides.\n", "Keep both sides\nalways.\n"))
        assert md_diff3 is not None
        snap_readme = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={}, conflicted_paths=frozenset({"README.md"}),
            structural_conflicts=(), diff3_files={"README.md": md_diff3},
        )
        self.assertTrue(
            verify_trivial_merge(snap_readme, {"README.md": ("100644", "2" * 40)}, {"README.md": b"Keep both sides safely always.\n"}).is_trivial
        )
        for red_path in ("AGENTS.md", "infra/deploy/setup.sh", "quality/contract/layers.json"):
            snap_red = MergeSnapshot(
                ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
                clean_blobs={}, conflicted_paths=frozenset({red_path}),
                structural_conflicts=(), diff3_files={red_path: md_diff3},
            )
            res_red = verify_trivial_merge(
                snap_red, {red_path: ("100644", "2" * 40)}, {red_path: b"Keep both sides safely always.\n"}
            )
            self.assertFalse(res_red.is_trivial, red_path)

        test_diff3 = parse_diff3(
            "import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n"
            + make_diff3_block(
                "        save(ref)\n        save(ref2)\n        self.assertEqual(2, n)\n",
                "        save(ref)\n        self.assertEqual(1, n)\n",
                "        save((ref,))\n        self.assertEqual(1, n)\n",
            )
        )
        assert test_diff3 is not None
        resolved_test = (
            b"import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n"
            b"        save((ref,))\n        save((ref2,))\n        self.assertEqual(2, n)\n"
        )
        clean_before = b"import unittest\nclass T2(unittest.TestCase):\n    def test_b(self) -> None:\n        save(ref)\n        self.assertTrue(ok)\n"
        clean_after = b"import unittest\nclass T2(unittest.TestCase):\n    def test_b(self) -> None:\n        save((ref,))\n        self.assertTrue(ok)\n"
        snap_t2 = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={"pkg/tests/test_other.py": ("100644", "1" * 40)},
            conflicted_paths=frozenset({"pkg/tests/test_reg.py"}),
            structural_conflicts=(), diff3_files={"pkg/tests/test_reg.py": test_diff3},
        )
        res_t2 = verify_trivial_merge(
            snap_t2,
            {"pkg/tests/test_other.py": ("100644", "9" * 40), "pkg/tests/test_reg.py": ("100644", "2" * 40)},
            {"pkg/tests/test_other.py": clean_after, "pkg/tests/test_reg.py": resolved_test},
            clean_before_texts={"pkg/tests/test_other.py": clean_before},
        )
        self.assertTrue(res_t2.is_trivial, res_t2.reasons)

        prod_diff3 = parse_diff3(make_diff3_block("X = 2\n", "X = 1\n", "X = 3\n"))
        assert prod_diff3 is not None
        snap_mixed = MergeSnapshot(
            ours_sha="a" * 40, theirs_sha="b" * 40, base_sha="c" * 40,
            clean_blobs={},
            conflicted_paths=frozenset({"pkg/prod.py", "pkg/tests/test_reg.py"}),
            structural_conflicts=(),
            diff3_files={"pkg/prod.py": prod_diff3, "pkg/tests/test_reg.py": test_diff3},
        )
        res_mixed = verify_trivial_merge(
            snap_mixed,
            {"pkg/prod.py": ("100644", "3" * 40), "pkg/tests/test_reg.py": ("100644", "2" * 40)},
            {"pkg/prod.py": b"X = 2\n", "pkg/tests/test_reg.py": resolved_test},
        )
        self.assertFalse(res_mixed.is_trivial)


class ParseAgentVerdictTest(unittest.TestCase):
    def test_parses_valid_trivial_and_significant_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "verdict.json"
            p.write_text(json.dumps({"verdict": "trivial", "summary": "Kept both imports."}))
            v = parse_agent_verdict(p)
            self.assertEqual(v.verdict, Verdict.TRIVIAL)
            self.assertEqual(v.summary, "Kept both imports.")

            p.write_text(json.dumps({"verdict": "significant", "summary": "Adjusted call signature."}))
            v2 = parse_agent_verdict(p)
            self.assertEqual(v2.verdict, Verdict.SIGNIFICANT)
            self.assertEqual(v2.summary, "Adjusted call signature.")

    def test_missing_malformed_or_unknown_verdict_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            self.assertEqual(parse_agent_verdict(missing).verdict, Verdict.SIGNIFICANT)

            bad_json = Path(td) / "bad.json"
            bad_json.write_text("{not json")
            self.assertEqual(parse_agent_verdict(bad_json).verdict, Verdict.SIGNIFICANT)

            bad_val = Path(td) / "bad_val.json"
            bad_val.write_text(json.dumps({"verdict": "maybe", "summary": "unsure"}))
            self.assertEqual(parse_agent_verdict(bad_val).verdict, Verdict.SIGNIFICANT)

            empty_summary = Path(td) / "empty.json"
            empty_summary.write_text(json.dumps({"verdict": "trivial", "summary": "   "}))
            self.assertEqual(parse_agent_verdict(empty_summary).verdict, Verdict.SIGNIFICANT)


if __name__ == "__main__":
    unittest.main()
