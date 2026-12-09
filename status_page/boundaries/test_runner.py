"""Test-suite and branch-coverage runner boundary ABC and subprocess adapter.

User docs:
    Use `SubprocessTestSuiteRunner().run(repo_dir)` to execute
    `tools/run_tests.py --coverage --json-report ...` once per build, returning
    per-suite timings and per-file `coverage.py` line/branch data.

Maintainer docs:
    Stdlib-only boundary module depending on `forecast_common.subprocess_util`.
    Sets `STATUS_PAGE_SKIP_CODE_QUALITY_TESTS=1` in the child environment to
    prevent infinite recursion when `site/tests` invokes
    `python3 -m status_page build`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forecast_common.subprocess_util import RunCommand

SKIP_TESTS_ENV_VAR = "STATUS_PAGE_SKIP_CODE_QUALITY_TESTS"


@dataclass(frozen=True)
class SuiteTiming:
    """Per-suite test count, runtime, and pass status."""

    start_dir: str
    tests_run: int
    duration_seconds: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "startDir": self.start_dir,
            "testsRun": self.tests_run,
            "durationSeconds": round(self.duration_seconds, 3),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class FileCoverageData:
    """Per-file line and branch coverage parsed from `coverage.py` JSON."""

    path: str
    executed_lines: tuple[int, ...]
    missing_lines: tuple[int, ...]
    executed_branches: tuple[tuple[int, int], ...]
    missing_branches: tuple[tuple[int, int], ...]
    num_statements: int
    covered_lines: int
    num_branches: int
    covered_branches: int

    @property
    def branch_coverage_pct(self) -> float | None:
        denom = self.num_statements + self.num_branches
        if denom <= 0:
            return None
        return round(((self.covered_lines + self.covered_branches) / denom) * 100.0, 2)


@dataclass(frozen=True)
class TestRunSnapshot:
    """Combined suite timings and optional `coverage.py` branch data."""

    available: bool
    reason: str | None
    all_passed: bool
    total_tests: int
    total_duration_seconds: float
    suites: tuple[SuiteTiming, ...]
    coverage_available: bool
    coverage_reason: str | None
    coverage_version: str | None
    coverage_files: tuple[FileCoverageData, ...]


class TestSuiteRunner(ABC):
    """Abstract boundary for executing repository tests and reading coverage."""

    @abstractmethod
    def run(self, repo_dir: Path) -> TestRunSnapshot: ...


def _unavailable(reason: str) -> TestRunSnapshot:
    return TestRunSnapshot(False, reason, False, 0, 0.0, (), False, reason, None, ())


def _normalize_rel(raw_path: str, repo_dir: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_dir.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return raw_path.replace("\\", "/").lstrip("./")


def _parse_arcs(raw_arcs: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(raw_arcs, list):
        return ()
    return tuple((int(pair[0]), int(pair[1])) for pair in raw_arcs if isinstance(pair, list) and len(pair) == 2)


def parse_coverage_json(raw: Mapping[str, Any], repo_dir: Path) -> tuple[str | None, tuple[FileCoverageData, ...]]:
    """Parse `coverage.py` JSON payload into `(coverage_version, file_data)`."""
    meta = raw.get("meta")
    version = str(meta["version"]) if isinstance(meta, Mapping) and meta.get("version") else None
    files_obj = raw.get("files")
    if not isinstance(files_obj, Mapping):
        return version, ()
    parsed: list[FileCoverageData] = []
    for raw_path, entry in sorted(files_obj.items()):
        if not isinstance(entry, Mapping):
            continue
        summary = entry.get("summary")
        if not isinstance(summary, Mapping):
            continue
        parsed.append(
            FileCoverageData(
                path=_normalize_rel(str(raw_path), repo_dir),
                executed_lines=tuple(int(x) for x in entry.get("executed_lines", ())),
                missing_lines=tuple(int(x) for x in entry.get("missing_lines", ())),
                executed_branches=_parse_arcs(entry.get("executed_branches")),
                missing_branches=_parse_arcs(entry.get("missing_branches")),
                num_statements=int(summary.get("num_statements", 0)),
                covered_lines=int(summary.get("covered_lines", 0)),
                num_branches=int(summary.get("num_branches", 0)),
                covered_branches=int(summary.get("covered_branches", 0)),
            )
        )
    return version, tuple(parsed)


def _parse_run_report(report_path: Path, cov_path: Path, repo_dir: Path) -> TestRunSnapshot:
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    suites = tuple(
        SuiteTiming(
            start_dir=str(s["startDir"]),
            tests_run=int(s["testsRun"] or 0),
            duration_seconds=float(s["durationSeconds"]),
            passed=bool(s["passed"]),
        )
        for s in raw.get("suites", ())
    )
    cov_meta = raw.get("coverage") or {}
    cov_ok = bool(cov_meta.get("available")) and cov_path.is_file()
    cov_reason = None if cov_ok else (str(cov_meta.get("reason")) if cov_meta.get("reason") else "coverage JSON missing")
    cov_ver, cov_files = parse_coverage_json(json.loads(cov_path.read_text(encoding="utf-8")), repo_dir) if cov_ok else (None, ())
    return TestRunSnapshot(
        available=True, reason=None, all_passed=bool(raw.get("ok")),
        total_tests=int(raw.get("totalTests", 0)), total_duration_seconds=float(raw.get("totalDurationSeconds", 0.0)),
        suites=suites, coverage_available=cov_ok, coverage_reason=cov_reason,
        coverage_version=cov_ver, coverage_files=cov_files,
    )


class SubprocessTestSuiteRunner(TestSuiteRunner):
    """Thin `TestSuiteRunner` invoking `tools/run_tests.py --coverage`."""

    def __init__(
        self,
        *,
        python_bin: str = sys.executable,
        run_cmd: RunCommand = subprocess.run,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._python_bin = python_bin
        self._run_cmd = run_cmd
        self._env = env

    def run(self, repo_dir: Path) -> TestRunSnapshot:
        base_env = dict(os.environ if self._env is None else self._env)
        if base_env.get(SKIP_TESTS_ENV_VAR) == "1":
            return _unavailable("skipped (nested test run)")
        if not (repo_dir / "tools" / "run_tests.py").is_file():
            return _unavailable("tools/run_tests.py not found")
        base_env[SKIP_TESTS_ENV_VAR] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            cov_json, rep_json = Path(tmp) / "coverage.json", Path(tmp) / "report.json"
            cmd = (
                self._python_bin, "tools/run_tests.py", "--quiet", "--coverage",
                "--coverage-json", str(cov_json), "--json-report", str(rep_json),
            )
            try:
                self._run_cmd(cmd, cwd=repo_dir, env=base_env, capture_output=True, text=True, check=False)
            except OSError as exc:
                return _unavailable(f"failed invoking test runner: {exc}")
            if not rep_json.is_file():
                return _unavailable("test runner did not emit JSON report")
            return _parse_run_report(rep_json, cov_json, repo_dir)
