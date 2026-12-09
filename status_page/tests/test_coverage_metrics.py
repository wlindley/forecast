"""Boundary unit tests for `status_page.coverage_metrics`."""
from __future__ import annotations

import unittest

from status_page.boundaries.git_history import MergeDiffRecord
from status_page.boundaries.test_runner import FileCoverageData
from status_page.coverage_metrics import (
    aggregate_package_coverage,
    compute_diff_coverage,
    parse_unified_diff_added_lines,
)


class CoverageMetricsTest(unittest.TestCase):
    def test_parses_unified_diff_hunks_and_skips_deletions(self) -> None:
        diff = (
            "+++ b/pkg/mod.py\n"
            "@@ -1,2 +10,3 @@\n"
            "@@ -20,2 +30,0 @@\n"
            "@@ -40 +50 @@\n"
            "+++ /dev/null\n"
            "@@ -1,5 +0,0 @@\n"
        )
        parsed = parse_unified_diff_added_lines(diff)
        self.assertEqual(parsed, {"pkg/mod.py": frozenset({10, 11, 12, 50})})

    def test_aggregates_package_branch_coverage_and_computes_diff_coverage(self) -> None:
        files = (
            FileCoverageData(
                path="quality/schema.py",
                executed_lines=(10, 11, 50), missing_lines=(12,),
                executed_branches=((10, 11), (50, 51)), missing_branches=((10, 12),),
                num_statements=4, covered_lines=3, num_branches=3, covered_branches=2,
            ),
            FileCoverageData(
                path="other/ignored.py",
                executed_lines=(1,), missing_lines=(), executed_branches=(), missing_branches=(),
                num_statements=1, covered_lines=1, num_branches=0, covered_branches=0,
            ),
        )
        pkgs = aggregate_package_coverage(files, (("quality", "quality"),))
        self.assertEqual(len(pkgs), 1)
        self.assertEqual(pkgs[0].package, "quality")
        self.assertAlmostEqual(pkgs[0].branch_coverage_pct, 71.43, places=2)

        merge = MergeDiffRecord(
            "a" * 40, "aaaaaaa", "Merge #55", True,
            "+++ b/quality/schema.py\n@@ -1,0 +10,3 @@\n",
        )
        diff_cov = compute_diff_coverage(merge, files, coverage_available=True)
        self.assertTrue(diff_cov.available)
        self.assertIsNone(diff_cov.reason)
        self.assertEqual((diff_cov.changed_executable_lines, diff_cov.covered_changed_lines), (3, 2))
        self.assertEqual((diff_cov.changed_branches, diff_cov.covered_changed_branches), (2, 1))
        self.assertAlmostEqual(diff_cov.diff_branch_coverage_pct or 0.0, 60.0, places=2)

    def test_diff_coverage_handles_no_python_changes_and_unavailable_cases(self) -> None:
        docs_merge = MergeDiffRecord("b" * 40, "bbbbbbb", "Docs", False, "+++ b/README.md\n@@ -1,0 +1,2 @@\n")
        res = compute_diff_coverage(docs_merge, (), coverage_available=True)
        self.assertTrue(res.available)
        self.assertIsNone(res.diff_branch_coverage_pct)
        self.assertIn("no executable", res.reason or "")
        unavail = compute_diff_coverage(docs_merge, (), coverage_available=False, coverage_reason="not installed")
        self.assertFalse(unavail.available)
        self.assertEqual(unavail.reason, "not installed")
        no_parent = compute_diff_coverage(None, (), coverage_available=True)
        self.assertFalse(no_parent.available)

    def test_aggregates_longest_matching_root_and_forecast_common(self) -> None:
        files = (
            FileCoverageData("forecast_common/clock.py", (1, 2), (), (), (), 2, 2, 0, 0),
            FileCoverageData("tools/issue_agent/app.py", (1,), (2,), (), (), 2, 1, 0, 0),
        )
        pkgs = aggregate_package_coverage(
            files, (("tools", "tools"), ("issue_agent", "tools/issue_agent"), ("forecast_common", "forecast_common"))
        )
        by_name = {p.package: p.branch_coverage_pct for p in pkgs}
        self.assertEqual(by_name, {"forecast_common": 100.0, "issue_agent": 50.0})


if __name__ == "__main__":
    unittest.main()
