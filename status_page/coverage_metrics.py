"""Pure branch-coverage aggregation and per-merge diff-coverage calculators.

User docs:
    Call `aggregate_package_coverage(coverage_files, package_roots)` for
    per-package branch coverage summaries and
    `compute_diff_coverage(merge_diff, coverage_files, ...)` for report-only
    branch coverage on the changed lines of the latest merge commit.

Maintainer docs:
    Depends on `status_page.boundaries.{git_history,test_runner}` and
    `status_page.code_quality_models`. Zero subprocess or filesystem I/O.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from status_page.boundaries.git_history import MergeDiffRecord
from status_page.boundaries.test_runner import FileCoverageData
from status_page.code_quality_models import DiffCoverageSummary, PackageCoverageSummary

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_unified_diff_added_lines(diff_text: str) -> dict[str, frozenset[int]]:
    """Parse `git diff --unified=0` output into `{rel_path: frozenset(added_line_numbers)}`."""
    by_file: dict[str, set[int]] = {}
    current_path: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current_path = None
            else:
                current_path = target[2:] if target.startswith("b/") else target
            continue
        if current_path is None or not line.startswith("@@ "):
            continue
        match = _HUNK_RE.match(line)
        if match is None:
            continue
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count > 0:
            by_file.setdefault(current_path, set()).update(range(start, start + count))
    return {path: frozenset(lines) for path, lines in by_file.items() if lines}


def _match_package(rel_path: str, package_roots: Sequence[tuple[str, str]]) -> str | None:
    for pkg, root in sorted(package_roots, key=lambda item: (-len(item[1]), item[0])):
        if rel_path == root or rel_path.startswith(root + "/"):
            return pkg
    return None


def aggregate_package_coverage(
    coverage_files: Sequence[FileCoverageData],
    package_roots: Sequence[tuple[str, str]],
) -> tuple[PackageCoverageSummary, ...]:
    """Aggregate line and branch counts across files belonging to each package."""
    buckets: dict[str, list[int]] = {}
    for fc in coverage_files:
        pkg = _match_package(fc.path, package_roots)
        if pkg is None:
            continue
        acc = buckets.setdefault(pkg, [0, 0, 0, 0])
        acc[0] += fc.covered_lines
        acc[1] += fc.num_statements
        acc[2] += fc.covered_branches
        acc[3] += fc.num_branches
    out: list[PackageCoverageSummary] = []
    for pkg in sorted(buckets):
        cov_l, tot_l, cov_b, tot_b = buckets[pkg]
        denom = tot_l + tot_b
        if denom <= 0:
            continue
        pct = round(((cov_l + cov_b) / denom) * 100.0, 2)
        out.append(PackageCoverageSummary(pkg, pct, cov_l, tot_l, cov_b, tot_b))
    return tuple(out)


def _tally_diff_coverage(
    changed_by_file: dict[str, frozenset[int]],
    cov_by_path: dict[str, FileCoverageData],
) -> tuple[int, int, int, int]:
    tot_l = cov_l = tot_b = cov_b = 0
    for path, changed in changed_by_file.items():
        if not path.endswith(".py") or path not in cov_by_path:
            continue
        fc = cov_by_path[path]
        exec_set, miss_set = set(fc.executed_lines), set(fc.missing_lines)
        tot_l += len(changed & (exec_set | miss_set))
        cov_l += len(changed & exec_set)
        exec_arcs = [arc for arc in fc.executed_branches if arc[0] in changed]
        miss_arcs = [arc for arc in fc.missing_branches if arc[0] in changed]
        cov_b += len(exec_arcs)
        tot_b += len(exec_arcs) + len(miss_arcs)
    return tot_l, cov_l, tot_b, cov_b


def compute_diff_coverage(
    merge_diff: MergeDiffRecord | None,
    coverage_files: Sequence[FileCoverageData],
    *,
    coverage_available: bool,
    coverage_reason: str | None = None,
) -> DiffCoverageSummary:
    """Compute report-only branch coverage on changed Python lines of a merge diff."""
    if not coverage_available:
        return DiffCoverageSummary(False, coverage_reason or "coverage unavailable", None, None, None, False, 0, 0, 0, 0, None)
    if merge_diff is None:
        return DiffCoverageSummary(False, "no parent commit available for diff", None, None, None, False, 0, 0, 0, 0, None)
    tot_l, cov_l, tot_b, cov_b = _tally_diff_coverage(
        parse_unified_diff_added_lines(merge_diff.diff_text),
        {fc.path: fc for fc in coverage_files},
    )
    denom = tot_l + tot_b
    if denom == 0:
        return DiffCoverageSummary(
            True, "no executable Python lines changed", merge_diff.commit_sha, merge_diff.commit_short_sha,
            merge_diff.commit_subject, merge_diff.is_merge_commit, 0, 0, 0, 0, None,
        )
    pct = round(((cov_l + cov_b) / denom) * 100.0, 2)
    return DiffCoverageSummary(
        True, None, merge_diff.commit_sha, merge_diff.commit_short_sha, merge_diff.commit_subject,
        merge_diff.is_merge_commit, tot_l, cov_l, tot_b, cov_b, pct,
    )
