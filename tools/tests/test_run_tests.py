"""Boundary tests for tools/run_tests.py (auto-discovery and runner guards)."""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from run_tests import (
    REQUIRED_SUITES,
    CoverageOutcome,
    RunReport,
    SuiteResult,
    TestSuite,
    discover_suites,
    main,
    parse_tests_run,
    resolve_top_level_dir,
    run_all_suites,
    select_suites,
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
        if "-s" in cmd:
            rc, output = self._responses[cmd[cmd.index("-s") + 1]]
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "combine" in cmd:
            rc, output = self._responses.get("coverage:combine", (0, ""))
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "json" in cmd:
            rc, output = self._responses.get("coverage:json", (0, ""))
            if rc == 0 and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text('{"files": {}, "totals": {}}\n', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        raise KeyError(f"Unexpected command: {cmd!r}")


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

    def test_coverage_mode_wraps_commands_combines_and_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            cov_json = root / "out" / "cov.json"
            report_json = root / "out" / "report.json"
            fake = FakeRunner({"a/tests": (0, "Ran 3 tests in 0.01s\nOK\n")})
            ticks = iter([10.0, 11.25])
            buf = io.StringIO()
            rc = main(
                ["--coverage", "--coverage-json", str(cov_json), "--json-report", str(report_json), "a/tests"],
                repo_root=root,
                stream=buf,
                run_cmd=fake,
                has_coverage=lambda: True,
                monotonic=lambda: next(ticks),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cov_json.is_file())
            payload = json.loads(report_json.read_text(encoding="utf-8"))
        self.assertEqual(len(fake.calls), 3)
        self.assertIn("--branch", fake.calls[0][0])
        self.assertIn("--parallel-mode", fake.calls[0][0])
        self.assertIn("combine", fake.calls[1][0])
        self.assertIn("json", fake.calls[2][0])
        self.assertEqual(payload["suites"][0]["durationSeconds"], 1.25)
        self.assertTrue(payload["coverage"]["available"])

    def test_coverage_mode_degrades_gracefully_when_coverage_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            fake = FakeRunner({"a/tests": (0, "Ran 2 tests in 0.01s\nOK\n")})
            report = run_all_suites(
                root, required_suites=frozenset(), run_cmd=fake, coverage=True, has_coverage=lambda: False
            )
        self.assertTrue(report.ok)
        self.assertEqual(report.coverage, CoverageOutcome(False, "coverage package not installed", None))
        self.assertNotIn("coverage", fake.calls[0][0])


class CliAndEndToEndTest(unittest.TestCase):
    def test_select_suites_supports_exact_and_prefix_and_rejects_unmatched(self) -> None:
        suites = (TestSuite("a/tests", "."), TestSuite("infra/x/tests", None))
        self.assertEqual(select_suites(suites, ("a/tests",)), (suites[0],))
        self.assertEqual(select_suites(suites, ("infra",)), (suites[1],))
        with self.assertRaises(ValueError):
            select_suites(suites, ("nonexistent",))

    def test_main_list_prints_suites_without_executing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "pkg" / "__init__.py")
            _touch(root / "pkg" / "tests" / "__init__.py")
            _touch(root / "pkg" / "tests" / "test_ok.py")
            buf = io.StringIO()
            fake = FakeRunner({})
            rc = main(["--list"], repo_root=root, stream=buf, run_cmd=fake)
        self.assertEqual(rc, 0)
        self.assertEqual(fake.calls, [])
        self.assertIn("pkg/tests", buf.getvalue())
        self.assertIn("-t .", buf.getvalue())

    def test_main_runs_real_unittest_subprocesses_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "demo" / "__init__.py")
            _touch(root / "demo" / "mod.py", "VALUE = 42\n")
            _touch(root / "demo" / "tests" / "__init__.py")
            _touch(
                root / "demo" / "tests" / "test_mod.py",
                "import unittest\nfrom demo.mod import VALUE\n"
                "class T(unittest.TestCase):\n"
                "    def test_val(self): self.assertEqual(VALUE, 42)\n",
            )
            buf = io.StringIO()
            rc = main(["demo/tests"], repo_root=root, stream=buf)
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("1/1 suites passed (1 tests)", buf.getvalue())

    def test_main_returns_nonzero_on_unmatched_filter_or_failed_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            buf = io.StringIO()
            self.assertEqual(main(["nope"], repo_root=root, stream=buf), 2)
            fake = FakeRunner({"a/tests": (1, "Ran 1 test in 0.00s\nFAILED\n")})
            rc = main(["a/tests"], repo_root=root, stream=buf, run_cmd=fake)
        self.assertEqual(rc, 1)

    def test_repo_root_discovers_all_required_suites(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        discovered = {s.start_dir: s.top_level_dir for s in discover_suites(repo_root)}
        self.assertTrue(REQUIRED_SUITES <= discovered.keys(), REQUIRED_SUITES - discovered.keys())
        self.assertEqual(discovered["forecast_data/tests"], ".")
        self.assertEqual(discovered["tools/issue_agent/tests"], "tools")
        self.assertEqual(discovered["infra/budget-guard/tests"], "infra/budget-guard")
        self.assertIsNone(discovered["infra/github/tests"])


if __name__ == "__main__":
    unittest.main()
