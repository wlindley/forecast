"""Boundary tests for `quality.analyzers.docs` and `quality.ratchet`.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Covers User/Consumer & Maintainer docstring header variants, partial/empty
    docstrings, allowlist matching, new violations, and stale entry detection.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quality.analyzers.docs import analyze_docs
from quality.contract import AllowlistContract, AllowlistEntry, LayerContract, PackageSpec
from quality.discovery import discover_repo
from quality.ratchet import evaluate_ratchet
from quality.schema import Violation, ViolationKind


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DocsAndRatchetTest(unittest.TestCase):
    def test_docs_analyzer_accepts_variants_and_flags_missing_sections(self) -> None:
        contract = LayerContract((PackageSpec("pkg", "pkg", ("pkg",), (), ("pkg",)),))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pkg" / "__init__.py", '"""Pkg.\n\nUser / Consumer:\n    ok\n\nDeveloper / Maintainer:\n    ok\n"""\n')
            _write(root / "pkg" / "good.py", '"""Mod.\n\nUser docs:\n    a\n\nMaintainer docs:\n    b\n"""\n')
            _write(root / "pkg" / "only_user.py", '"""Mod.\n\nConsumer:\n    a\n"""\n')
            _write(root / "pkg" / "only_maint.py", '"""Mod.\n\nMaintainer:\n    b\n"""\n')
            _write(root / "pkg" / "empty.py", "X = 1\n")
            report = analyze_docs(discover_repo(root, contract))

        self.assertEqual(report.module_count, 5)
        self.assertEqual(report.documented_count, 2)
        self.assertEqual(report.missing_user_count, 2)
        self.assertEqual(report.missing_maintainer_count, 2)
        self.assertEqual({v.path for v in report.violations}, {"pkg/empty.py", "pkg/only_maint.py", "pkg/only_user.py"})

    def test_ratchet_passes_on_exact_allowlist_and_fails_on_new_or_stale(self) -> None:
        v1 = Violation(ViolationKind.DEEP_IMPORT, "a.py", "b.c", 10, "deep")
        v2 = Violation(ViolationKind.FUNCTION_TOO_LONG, "a.py", "big", 20, "long")
        allow_v1 = AllowlistContract((AllowlistEntry(v1.key, "legacy"),))

        exact = evaluate_ratchet((v1,), allow_v1)
        self.assertTrue(exact.passed)
        self.assertEqual(exact.allowlisted_violations, (v1,))

        with_new = evaluate_ratchet((v1, v2), allow_v1)
        self.assertFalse(with_new.passed)
        self.assertEqual(with_new.new_violations, (v2,))
        self.assertEqual(with_new.stale_allowlist_entries, ())

        with_stale = evaluate_ratchet((), allow_v1)
        self.assertFalse(with_stale.passed)
        self.assertEqual(with_stale.stale_allowlist_entries, (v1.key,))


if __name__ == "__main__":
    unittest.main()
