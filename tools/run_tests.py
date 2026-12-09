#!/usr/bin/env python3
"""Auto-discovering repository unit-test runner for local dev and CI.

User docs:
    Run all unit test suites across the repository:
        python3 tools/run_tests.py
    List discovered suites and exact commands without running them:
        python3 tools/run_tests.py --list
    Run specific suites by relative `start_dir` prefix or exact path:
        python3 tools/run_tests.py tools/tests forecast_data/tests

    Any new `<pkg>/tests/` directory containing `test_*.py` files is discovered
    automatically with zero changes to `.github/workflows/tests.yml` or this
    script.

Maintainer docs:
    Stdlib-only leaf utility under `tools/`. `resolve_top_level_dir` derives
    unittest's `-t` argument from Python package layout (`__init__.py` chain)
    so top-level packages use `-t .`, nested subpackages use their enclosing
    non-package directory, and standalone script suites omit `-t`.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    # Ensure `python3 tools/run_tests.py` finds repo-root `forecast_common`.
    sys.path.insert(0, _REPO_ROOT)

from forecast_common.subprocess_util import RunCommand

IGNORED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
)
REQUIRED_SUITES: frozenset[str] = frozenset(
    {
        "forecast_common/tests",
        "forecast_data/tests",
        "forecasting/tests",
        "infra/agents-vm/tests",
        "infra/budget-guard/tests",
        "infra/deploy/tests",
        "infra/forecast-data/tests",
        "infra/github/tests",
        "infra/status-page/tests",
        "infra/webhook-dispatch/tests",
        "quality/tests",
        "site/tests",
        "status_page/tests",
        "tools/issue_agent/tests",
        "tools/tests",
    }
)
_RAN_TESTS_RE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)


@dataclass(frozen=True)
class TestSuite:
    """One discovered `unittest discover` target relative to repository root."""

    start_dir: str
    top_level_dir: str | None = None

    def __post_init__(self) -> None:
        if not self.start_dir or self.start_dir.startswith("/"):
            raise ValueError(f"start_dir must be a non-empty relative path: {self.start_dir!r}")
        if self.top_level_dir is not None and (
            not self.top_level_dir or self.top_level_dir.startswith("/")
        ):
            raise ValueError(f"top_level_dir must be None or relative: {self.top_level_dir!r}")

    def command(self, python_bin: str = sys.executable, *, verbose: bool = True) -> tuple[str, ...]:
        """Build the exact `python -m unittest discover` argv tuple."""
        args = [python_bin, "-m", "unittest", "discover"]
        if verbose:
            args.append("-v")
        args.extend(("-s", self.start_dir))
        if self.top_level_dir is not None:
            args.extend(("-t", self.top_level_dir))
        return tuple(args)


def _should_skip_dir(name: str) -> bool:
    return name.startswith(".") or name in IGNORED_DIRS


def _has_test_files(tests_dir: Path) -> bool:
    return any(
        entry.is_file() and entry.name.startswith("test_") and entry.name.endswith(".py")
        for entry in tests_dir.iterdir()
    )


def resolve_top_level_dir(repo_root: Path, tests_dir: Path) -> str | None:
    """Derive unittest `-t` from the `__init__.py` package chain above `tests_dir`.

    Why: `unittest discover` requires every directory strictly between `-t` and
    `-s` (and `-s` itself) to be an importable package. Walking up from
    `tests_dir` across `__init__.py` ancestors matches Python's exact import
    semantics without maintaining a hardcoded override table.
    """
    root = repo_root.resolve()
    target = tests_dir.resolve()
    target.relative_to(root)  # Raises ValueError if tests_dir is outside repo_root.
    if not (target / "__init__.py").is_file():
        return None
    cursor = target.parent
    while cursor != root and (cursor / "__init__.py").is_file():
        cursor = cursor.parent
    rel = cursor.relative_to(root).as_posix()
    return rel


def discover_suites(repo_root: Path) -> tuple[TestSuite, ...]:
    """Walk `repo_root` and return all discovered `TestSuite`s in sorted order."""
    root = repo_root.resolve()
    suites: list[TestSuite] = []
    for current, dirnames, _filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _should_skip_dir(d))
        cur_path = Path(current)
        if cur_path.name != "tests":
            continue
        # Do not descend inside a discovered tests/ tree; unittest discover traverses it.
        dirnames[:] = []
        if not _has_test_files(cur_path):
            continue
        start_dir = cur_path.relative_to(root).as_posix()
        top_level_dir = resolve_top_level_dir(root, cur_path)
        suites.append(TestSuite(start_dir=start_dir, top_level_dir=top_level_dir))
    return tuple(sorted(suites, key=lambda s: s.start_dir))


def parse_tests_run(output: str) -> int | None:
    """Return the test count from unittest's `Ran N test(s) in ...` summary."""
    matches = _RAN_TESTS_RE.findall(output)
    return int(matches[-1]) if matches else None


@dataclass(frozen=True)
class SuiteResult:
    """Outcome of running one discovered `TestSuite` subprocess."""

    suite: TestSuite
    returncode: int
    tests_run: int | None
    output: str

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and self.tests_run is not None and self.tests_run > 0

    @property
    def failure_reason(self) -> str | None:
        if self.returncode != 0:
            return f"exit code {self.returncode}"
        if self.tests_run is None:
            return "missing unittest summary line"
        if self.tests_run == 0:
            return "0 tests executed"
        return None


@dataclass(frozen=True)
class RunReport:
    """Aggregate report across all executed suites and required-suite checks."""

    results: tuple[SuiteResult, ...]
    missing_required: tuple[str, ...] = ()

    @property
    def total_tests(self) -> int:
        return sum(r.tests_run or 0 for r in self.results)

    @property
    def failed_suites(self) -> tuple[SuiteResult, ...]:
        return tuple(r for r in self.results if not r.passed)

    @property
    def ok(self) -> bool:
        return not self.missing_required and bool(self.results) and not self.failed_suites


def run_suite(
    suite: TestSuite,
    repo_root: Path,
    *,
    python_bin: str = sys.executable,
    run_cmd: RunCommand = subprocess.run,
    verbose: bool = True,
) -> SuiteResult:
    """Execute one `TestSuite` in an isolated subprocess from `repo_root`."""
    cmd = suite.command(python_bin=python_bin, verbose=verbose)
    proc = run_cmd(
        cmd,
        cwd=repo_root.resolve(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    output = proc.stdout or ""
    return SuiteResult(suite, proc.returncode, parse_tests_run(output), output)


def select_suites(suites: Sequence[TestSuite], filters: Sequence[str]) -> tuple[TestSuite, ...]:
    """Filter discovered suites by exact `start_dir` or path prefix."""
    if not filters:
        return tuple(suites)
    normalized = tuple(f.strip().strip("/") for f in filters if f.strip())
    selected = tuple(
        s for s in suites if any(s.start_dir == f or s.start_dir.startswith(f + "/") for f in normalized)
    )
    if not selected:
        raise ValueError(f"No test suites matched filters: {normalized!r}")
    return selected


def run_all_suites(
    repo_root: Path,
    *,
    required_suites: frozenset[str] = REQUIRED_SUITES,
    filters: Sequence[str] = (),
    python_bin: str = sys.executable,
    run_cmd: RunCommand = subprocess.run,
    verbose: bool = True,
    on_result: Callable[[int, int, SuiteResult], None] | None = None,
) -> RunReport:
    """Discover, validate, and run all selected suites without short-circuiting."""
    discovered = discover_suites(repo_root)
    missing = () if filters else tuple(sorted(required_suites - {s.start_dir for s in discovered}))
    selected = select_suites(discovered, filters)
    results: list[SuiteResult] = []
    for index, suite in enumerate(selected, start=1):
        result = run_suite(suite, repo_root, python_bin=python_bin, run_cmd=run_cmd, verbose=verbose)
        results.append(result)
        if on_result is not None:
            on_result(index, len(selected), result)
    return RunReport(results=tuple(results), missing_required=missing)


def _format_suite_result(index: int, total: int, result: SuiteResult) -> str:
    status = "PASS" if result.passed else f"FAIL ({result.failure_reason})"
    header = f"=== [{index}/{total}] {result.suite.start_dir} [{status}] ==="
    body = result.output.rstrip()
    return f"{header}\n{body}\n" if body else f"{header}\n"


def _format_summary(report: RunReport) -> str:
    passed = len(report.results) - len(report.failed_suites)
    lines = [f"Summary: {passed}/{len(report.results)} suites passed ({report.total_tests} tests)"]
    if report.missing_required:
        lines.append(f"Missing required suites: {', '.join(report.missing_required)}")
    for failed in report.failed_suites:
        lines.append(f"  FAILED: {failed.suite.start_dir} ({failed.failure_reason})")
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all repository unittest suites.")
    parser.add_argument("--list", action="store_true", help="List discovered suites and exit.")
    parser.add_argument("--quiet", action="store_true", help="Omit -v from unittest discover.")
    parser.add_argument("filters", nargs="*", help="Optional suite paths or prefixes to run.")
    return parser.parse_args(argv)


def _emit_result(out: TextIO, index: int, total: int, result: SuiteResult) -> None:
    out.write(_format_suite_result(index, total, result))
    out.flush()


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    stream: TextIO | None = None,
    run_cmd: RunCommand = subprocess.run,
) -> int:
    """Thin CLI entrypoint; returns 0 on pass, 1 on test failure, 2 on bad filter."""
    args = _parse_args(argv)
    root = repo_root or Path(__file__).resolve().parents[1]
    out = stream or sys.stdout
    try:
        if args.list:
            for suite in select_suites(discover_suites(root), args.filters):
                out.write(f"{suite.start_dir}: {' '.join(suite.command(verbose=not args.quiet))}\n")
            return 0
        report = run_all_suites(
            root,
            filters=args.filters,
            run_cmd=run_cmd,
            verbose=not args.quiet,
            on_result=lambda i, n, res: _emit_result(out, i, n, res),
        )
    except ValueError as exc:
        out.write(f"Error: {exc}\n")
        return 2
    out.write(_format_summary(report))
    out.flush()
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
