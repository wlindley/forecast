"""Boundary tests for tools/run_tests.py (auto-discovery and runner guards)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from run_tests import (
    RunReport,
    SuiteResult,
    TestSuite,
    discover_suites,
    parse_tests_run,
    resolve_top_level_dir,
    run_all_suites,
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


class FakeRunner:
    """Minimal fake subprocess.run boundary returning scripted CompletedProcess values."""

    def __init__(self, responses: dict[str, tuple[int, str]]) -> None:
        self._responses = responses
        self.calls: list[tuple[tuple[str, ...], Path]] = []

    def __call__(self, cmd: tuple[str, ...], *, cwd: Path, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((tuple(cmd), cwd))
        rc, output = self._responses[cmd[cmd.index("-s") + 1]]
        return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")


class RunnerGuardTest(unittest.TestCase):
    def test_parse_tests_run_extracts_count_or_none(self) -> None:
        self.assertEqual(parse_tests_run("Ran 1 test in 0.001s\nOK\n"), 1)
        self.assertEqual(parse_tests_run("Ran 42 tests in 0.123s\nOK\n"), 42)
        self.assertEqual(parse_tests_run("Ran 0 tests in 0.000s\nOK\n"), 0)
        self.assertIsNone(parse_tests_run("ModuleNotFoundError: boom\n"))

    def test_run_all_suites_passes_when_required_suites_run_nonzero_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            _touch(root / "b" / "tests" / "test_b.py")
            fake = FakeRunner({"a/tests": (0, "Ran 3 tests in 0.01s\nOK\n"), "b/tests": (0, "Ran 5 tests in 0.02s\nOK\n")})
            report = run_all_suites(root, required_suites=frozenset({"a/tests", "b/tests"}), run_cmd=fake)
        self.assertIsInstance(report, RunReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.total_tests, 8)
        self.assertEqual(report.failed_suites, ())
        self.assertEqual(report.missing_required, ())

    def test_fails_on_zero_tests_nonzero_exit_and_continues_remaining(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c"):
                _touch(root / name / "tests" / f"test_{name}.py")
            fake = FakeRunner({
                "a/tests": (1, "Ran 2 tests in 0.01s\nFAILED\n"),
                "b/tests": (0, "Ran 0 tests in 0.00s\nOK\n"),
                "c/tests": (0, "Ran 4 tests in 0.01s\nOK\n"),
            })
            report = run_all_suites(root, required_suites=frozenset(), run_cmd=fake)
        self.assertFalse(report.ok)
        self.assertEqual(len(fake.calls), 3)
        self.assertEqual([r.suite.start_dir for r in report.failed_suites], ["a/tests", "b/tests"])
        self.assertIn("exit code 1", report.results[0].failure_reason or "")
        self.assertIn("0 tests", report.results[1].failure_reason or "")
        self.assertTrue(report.results[2].passed)

    def test_fails_when_required_suite_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            fake = FakeRunner({"a/tests": (0, "Ran 1 test in 0.01s\nOK\n")})
            report = run_all_suites(root, required_suites=frozenset({"a/tests", "missing/tests"}), run_cmd=fake)
        self.assertFalse(report.ok)
        self.assertEqual(report.missing_required, ("missing/tests",))

    def test_suite_result_detects_missing_summary_line(self) -> None:
        result = SuiteResult(TestSuite("a/tests"), returncode=0, tests_run=None, output="unexpected")
        self.assertFalse(result.passed)
        self.assertIn("summary", (result.failure_reason or "").lower())


if __name__ == "__main__":
    unittest.main()
