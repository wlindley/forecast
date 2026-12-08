"""Boundary tests for tools/run_tests.py (auto-discovery and runner guards)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from run_tests import (
    TestSuite,
    discover_suites,
    resolve_top_level_dir,
)


def _touch(path: Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class DiscoveryTest(unittest.TestCase):
    def test_discovers_packages_subpackages_and_standalone_suites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Top-level package suite -> -t .
            _touch(root / "forecasting" / "__init__.py")
            _touch(root / "forecasting" / "tests" / "__init__.py")
            _touch(root / "forecasting" / "tests" / "test_alpha.py")
            # Subpackage inside non-package parent -> -t tools
            _touch(root / "tools" / "issue_agent" / "__init__.py")
            _touch(root / "tools" / "issue_agent" / "tests" / "__init__.py")
            _touch(root / "tools" / "issue_agent" / "tests" / "test_beta.py")
            # Direct tests package under non-package dir -> -t infra/budget-guard
            _touch(root / "infra" / "budget-guard" / "tests" / "__init__.py")
            _touch(root / "infra" / "budget-guard" / "tests" / "test_gamma.py")
            # Standalone tests dir without __init__.py -> no -t
            _touch(root / "infra" / "github" / "tests" / "test_delta.py")

            suites = discover_suites(root)

        self.assertEqual(
            suites,
            (
                TestSuite(start_dir="forecasting/tests", top_level_dir="."),
                TestSuite(start_dir="infra/budget-guard/tests", top_level_dir="infra/budget-guard"),
                TestSuite(start_dir="infra/github/tests", top_level_dir=None),
                TestSuite(start_dir="tools/issue_agent/tests", top_level_dir="tools"),
            ),
        )

    def test_ignores_hidden_dirs_venvs_empty_and_nested_test_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / ".git" / "tests" / "test_ignored.py")
            _touch(root / ".venv" / "lib" / "tests" / "test_ignored.py")
            _touch(root / "venv" / "tests" / "test_ignored.py")
            _touch(root / "empty_pkg" / "tests" / "helper.py")
            _touch(root / "pkg" / "tests" / "test_real.py")
            # Nested tests/ inside an already-discovered tests/ should not duplicate.
            _touch(root / "pkg" / "tests" / "nested" / "tests" / "test_sub.py")

            suites = discover_suites(root)

        self.assertEqual(suites, (TestSuite(start_dir="pkg/tests", top_level_dir=None),))

    def test_command_builds_expected_unittest_args(self) -> None:
        with_top = TestSuite(start_dir="forecast_data/tests", top_level_dir=".")
        self.assertEqual(
            with_top.command(python_bin="py3"),
            ("py3", "-m", "unittest", "discover", "-v", "-s", "forecast_data/tests", "-t", "."),
        )
        without_top = TestSuite(start_dir="infra/github/tests", top_level_dir=None)
        self.assertEqual(
            without_top.command(python_bin="py3", verbose=False),
            ("py3", "-m", "unittest", "discover", "-s", "infra/github/tests"),
        )

    def test_resolve_top_level_dir_rejects_outside_repo(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with self.assertRaises(ValueError):
                resolve_top_level_dir(Path(a), Path(b))


if __name__ == "__main__":
    unittest.main()
