from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from run_tests import (
    CONSOLIDATED_MYPY_ENV,
    CONSOLIDATED_MYPY_SUITE,
    CONSOLIDATED_MYPY_TARGETS,
    REQUIRED_SUITES,
    CoverageOutcome,
    RunReport,
    SuiteResult,
    TestSuite,
    default_jobs,
    discover_suites,
    main,
    merge_shard_results,
    parse_tests_run,
    resolve_top_level_dir,
    run_all_suites,
    select_suites,
    shard_suite_modules,
)
from tests.fakes import FakeRunner


def _touch(path: Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class DiscoveryTest(unittest.TestCase):
    def test_discovers_packages_subpackages_and_standalone_suites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "forecasting" / "__init__.py")
            _touch(root / "forecasting" / "tests" / "__init__.py")
            _touch(root / "forecasting" / "tests" / "test_alpha.py")
            _touch(root / "tools" / "issue_agent" / "__init__.py")
            _touch(root / "tools" / "issue_agent" / "tests" / "__init__.py")
            _touch(root / "tools" / "issue_agent" / "tests" / "test_beta.py")
            _touch(root / "infra" / "budget-guard" / "tests" / "__init__.py")
            _touch(root / "infra" / "budget-guard" / "tests" / "test_gamma.py")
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

    def test_consolidated_mypy_targets_cover_every_typecheck_suite(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        covered = set(CONSOLIDATED_MYPY_TARGETS)
        for path in sorted(repo_root.rglob("test_typecheck.py")):
            if "node_modules" in path.parts or ".git" in path.parts:
                continue
            pkg_root = path.relative_to(repo_root).parents[1].as_posix()
            self.assertTrue(
                any(target == pkg_root or target.startswith(pkg_root + "/") for target in covered),
                f"{path} is not covered by CONSOLIDATED_MYPY_TARGETS",
            )


class ParallelShardingAndMypyTest(unittest.TestCase):
    def test_default_jobs_caps_low_memory_hosts_and_scales_with_cpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            low_mem = Path(tmp) / "low_meminfo"
            low_mem.write_text("MemTotal:        3800000 kB\n", encoding="utf-8")
            high_mem = Path(tmp) / "high_meminfo"
            high_mem.write_text("MemTotal:       16000000 kB\n", encoding="utf-8")
            self.assertEqual(default_jobs(cpu_count=4, meminfo_path=low_mem), 1)
            self.assertEqual(default_jobs(cpu_count=8, meminfo_path=high_mem), 4)
            self.assertEqual(default_jobs(cpu_count=2, meminfo_path=high_mem), 2)
            self.assertEqual(default_jobs(cpu_count=3, meminfo_path=Path(tmp) / "missing"), 3)

    def test_shard_suite_modules_balances_large_suites_and_skips_small_or_unrooted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "big" / "__init__.py")
            _touch(root / "big" / "tests" / "__init__.py")
            for idx in range(6):
                _touch(root / "big" / "tests" / f"test_{idx:02d}.py", "x" * ((idx + 1) * 100))
            suite = TestSuite("big/tests", ".")
            self.assertEqual(shard_suite_modules(suite, root, jobs=1, min_files=4, min_bytes=100), ())
            self.assertEqual(shard_suite_modules(TestSuite("big/tests", None), root, jobs=3, min_files=4, min_bytes=100), ())
            shards = shard_suite_modules(suite, root, jobs=3, min_files=4, min_bytes=100)
        self.assertEqual(len(shards), 3)
        flattened = sorted(mod for shard in shards for mod in shard)
        self.assertEqual(flattened, [f"big.tests.test_{idx:02d}" for idx in range(6)])
        cmd = suite.command(python_bin="py3", verbose=False, modules=shards[0])
        self.assertEqual(cmd[:3], ("py3", "-m", "unittest"))
        self.assertEqual(cmd[3:], shards[0])

    def test_merge_shard_results_aggregates_counts_and_propagates_failures(self) -> None:
        suite = TestSuite("pkg/tests", ".")
        ok1 = SuiteResult(suite, 0, 4, "out1\n", 1.2)
        ok2 = SuiteResult(suite, 0, 6, "out2\n", 0.8)
        merged_ok = merge_shard_results(suite, (ok1, ok2))
        self.assertTrue(merged_ok.passed)
        self.assertEqual(merged_ok.tests_run, 10)
        self.assertAlmostEqual(merged_ok.duration_seconds, 2.0)

        merged_fail = merge_shard_results(suite, (ok1, SuiteResult(suite, 1, 2, "err\n", 0.5)))
        self.assertFalse(merged_fail.passed)
        self.assertEqual(merged_fail.returncode, 1)

        merged_zero = merge_shard_results(suite, (ok1, SuiteResult(suite, 0, 0, "Ran 0 tests\n", 0.1)))
        self.assertFalse(merged_zero.passed)
        self.assertEqual(merged_zero.tests_run, 0)

        merged_none = merge_shard_results(suite, (ok1, SuiteResult(suite, 0, None, "boom\n", 0.1)))
        self.assertFalse(merged_none.passed)
        self.assertIsNone(merged_none.tests_run)

    def test_parallel_and_consolidated_mypy_runs_once_and_preserves_result_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c"):
                _touch(root / name / "tests" / f"test_{name}.py")
            cache_dir = root / "mypy_cache"
            fake = FakeRunner({
                "a/tests": (0, "Ran 2 tests in 0.01s\nOK\n"),
                "b/tests": (0, "Ran 3 tests in 0.01s\nOK\n"),
                "c/tests": (0, "Ran 4 tests in 0.01s\nOK\n"),
                "mypy": (0, "Success: no issues found\n"),
            })
            report = run_all_suites(
                root, required_suites=frozenset(), run_cmd=fake, jobs=2,
                consolidated_mypy=True, mypy_cache_dir=cache_dir,
            )
        self.assertTrue(report.ok)
        self.assertEqual([r.suite.start_dir for r in report.results], ["a/tests", "b/tests", "c/tests", CONSOLIDATED_MYPY_SUITE])
        self.assertEqual(report.total_tests, 10)
        mypy_calls = [c for c, _ in fake.calls if "mypy" in c]
        self.assertEqual(len(mypy_calls), 1)
        self.assertIn("--cache-dir", mypy_calls[0])
        self.assertIn(str(cache_dir), mypy_calls[0])
        self.assertNotIn("--no-incremental", mypy_calls[0])
        suite_envs = [env for (cmd, _), env in zip(fake.calls, fake.envs) if "-s" in cmd]
        self.assertTrue(all(env is not None and CONSOLIDATED_MYPY_ENV in env for env in suite_envs))

    def test_consolidated_mypy_skipped_when_filtered_and_rejects_bad_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "a" / "tests" / "test_a.py")
            fake = FakeRunner({"a/tests": (0, "Ran 1 test in 0.01s\nOK\n")})
            report = run_all_suites(
                root, required_suites=frozenset(), filters=("a/tests",),
                run_cmd=fake, jobs=2, consolidated_mypy=True,
            )
            self.assertTrue(report.ok)
            self.assertEqual([r.suite.start_dir for r in report.results], ["a/tests"])
            with self.assertRaises(ValueError):
                run_all_suites(root, required_suites=frozenset(), run_cmd=fake, jobs=0)

    def test_sharded_suite_runs_real_unittest_modules_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "demo" / "__init__.py")
            _touch(root / "demo" / "tests" / "__init__.py")
            for idx in range(16):
                pad = " " * 13_000
                _touch(
                    root / "demo" / "tests" / f"test_m{idx:02d}.py",
                    f"import unittest\nPAD = {pad!r}\nclass T{idx}(unittest.TestCase):\n"
                    f"    def test_ok(self): self.assertEqual({idx}, {idx})\n",
                )
            buf = io.StringIO()
            rc = main(["-j", "2", "--quiet", "demo/tests"], repo_root=root, stream=buf)
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("1/1 suites passed (16 tests)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
