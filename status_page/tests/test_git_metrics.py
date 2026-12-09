"""Boundary unit tests for `status_page.git_metrics` (hygiene & hotspots)."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from status_page.boundaries.git_history import CommitRecord, FileStat, GitHistorySnapshot
from status_page.git_metrics import (
    compute_commit_hygiene,
    compute_hotspots,
    count_production_sloc,
    normalize_git_path,
)

NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)


class CommitHygieneTest(unittest.TestCase):
    def test_excludes_markdown_lockfiles_binaries_and_computes_p90_and_max(self) -> None:
        commits = (
            CommitRecord("c1", NOW - timedelta(days=1), (FileStat("a.py", 60, 40), FileStat("README.md", 500, 0))),
            CommitRecord("c2", NOW - timedelta(days=2), (FileStat("b.py", 150, 70), FileStat("package-lock.json", 999, 0))),
            CommitRecord("c3", NOW - timedelta(days=3), (FileStat("docs/plan.md", 300, 0), FileStat("img.png", 0, 0, True))),
            CommitRecord("c4", NOW - timedelta(days=10), (FileStat("old.py", 900, 0),)),
        )
        history = GitHistorySnapshot(False, NOW - timedelta(days=30), commits, None)
        res = compute_commit_hygiene(history, NOW)
        self.assertEqual(res.commit_count, 2)
        self.assertEqual(res.under_limit_count, 1)
        self.assertEqual(res.pct_under_limit, 50.0)
        self.assertEqual(res.p90_loc, 220)
        self.assertEqual(res.max_loc, 220)
        self.assertEqual(res.available_history_days, 30.0)

    def test_handles_zero_commits_gracefully(self) -> None:
        res = compute_commit_hygiene(GitHistorySnapshot(True, None, (), None), NOW)
        self.assertTrue(res.is_shallow)
        self.assertEqual(res.commit_count, 0)
        self.assertIsNone(res.pct_under_limit)
        self.assertIsNone(res.p90_loc)
        self.assertIsNone(res.max_loc)


class HotspotsAndSlocTest(unittest.TestCase):
    def test_normalize_git_path_handles_braced_and_plain_renames(self) -> None:
        self.assertEqual(normalize_git_path("a/{old.py => new.py}"), "a/new.py")
        self.assertEqual(normalize_git_path("old/x.py => new/y.py"), "new/y.py")
        self.assertEqual(normalize_git_path("pkg/{ => sub}/m.py"), "pkg/sub/m.py")
        self.assertEqual(normalize_git_path("plain/file.ts"), "plain/file.ts")

    def test_count_production_sloc_excludes_comments_blank_lines_and_docstrings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py = root / "mod.py"
            py.write_text('"""Module doc.\n\nLine 2.\n"""\n# comment\n\ndef f():\n    """Fn doc."""\n    return 1\n', encoding="utf-8")
            ts = root / "view.tsx"
            ts.write_text("/* block\ncomment */\n// line\nexport const X = 1;\n\nexport const Y = 2;\n", encoding="utf-8")
            self.assertEqual(count_production_sloc(py), 2)
            self.assertEqual(count_production_sloc(ts), 2)

    def test_hotspots_half_life_rank_shallow_window_and_weakly_tested_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "hot.py").write_text("\n".join(f"x{i} = {i}" for i in range(20)) + "\n", encoding="utf-8")
            (root / "pkg" / "small.ts").write_text("export const a = 1;\n", encoding="utf-8")
            (root / "pkg" / "tests").mkdir()
            (root / "pkg" / "tests" / "test_hot.py").write_text("assert True\n", encoding="utf-8")

            commits = (
                CommitRecord("c1", NOW, (FileStat("pkg/{old.py => hot.py}", 10, 5),)),
                CommitRecord("c2", NOW - timedelta(days=14), (FileStat("pkg/hot.py", 10, 5),)),
                CommitRecord("c3", NOW - timedelta(days=28), (FileStat("pkg/small.ts", 1, 0),)),
            )
            history = GitHistorySnapshot(True, NOW - timedelta(days=28), commits, None)
            res = compute_hotspots(
                root, history, NOW,
                package_roots=(("pkg", "pkg"),),
                coverage_by_path={"pkg/hot.py": 65.0},
            )

        self.assertTrue(res.is_shallow)
        self.assertEqual(res.window_days, 28.0)
        self.assertEqual(res.total_files_analyzed, 2)
        self.assertEqual([e.path for e in res.entries], ["pkg/hot.py", "pkg/small.ts"])
        top = res.entries[0]
        self.assertAlmostEqual(top.weighted_revisions, 1.5, places=3)
        self.assertAlmostEqual(top.relative_churn, 1.5, places=3)
        self.assertEqual(top.branch_coverage_pct, 65.0)
        self.assertTrue(top.weakly_tested)
        self.assertIsNone(res.entries[1].branch_coverage_pct)
        self.assertFalse(res.entries[1].weakly_tested)


if __name__ == "__main__":
    unittest.main()
