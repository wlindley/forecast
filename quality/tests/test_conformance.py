from __future__ import annotations

import pathlib
import unittest

from quality import run_quality_analysis

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class RepositoryConformanceTest(unittest.TestCase):
    def test_repository_conformance_ratchet_passes(self) -> None:
        report = run_quality_analysis(_REPO_ROOT)
        new_lines = [
            f"  [{v.kind.value}] {v.path}:{v.line} ({v.symbol}): {v.detail}"
            for v in report.ratchet.new_violations
        ]
        self.assertEqual(
            report.ratchet.new_violations,
            (),
            "New conformance violations detected:\n" + "\n".join(new_lines),
        )
        self.assertEqual(
            report.ratchet.stale_allowlist_entries,
            (),
            "Stale entries in quality/contract/allowlist.json (remove them so the allowlist shrinks):\n  "
            + "\n  ".join(report.ratchet.stale_allowlist_entries),
        )
        quality_violations = tuple(v for v in report.all_violations if v.path.startswith("quality/"))
        self.assertEqual(quality_violations, (), f"quality/ package must have zero violations: {quality_violations}")
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
