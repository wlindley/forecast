#!/usr/bin/env python3

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

COVERAGE_OMIT = "*/tests/*,site/node_modules/*,*/__pycache__/*"
DEFAULT_MAX_JOBS = 4
LOW_MEMORY_KIB_THRESHOLD = 4_500_000
DEFAULT_SHARD_MIN_FILES = 16
DEFAULT_SHARD_MIN_BYTES = 200_000
MAX_SUITE_SHARDS = 3
CONSOLIDATED_MYPY_ENV = "FORECAST_CONSOLIDATED_MYPY_TARGETS"
CONSOLIDATED_MYPY_SUITE = "mypy/consolidated"
CONSOLIDATED_MYPY_PATH = ("tools", "infra/deploy")
CONSOLIDATED_MYPY_TARGETS: tuple[str, ...] = (
    "backtesting",
    "code_review",
    "forecast_common",
    "forecast_data",
    "forecasting",
    "infra/deploy/forecast_deploy",
    "mutation_testing",
    "quality",
    "status_page",
    "tools/issue_agent",
    "tools/boundaries.py",
    "tools/run_tests.py",
)
MYPY_COMMON_FLAGS: tuple[str, ...] = (
    "--follow-imports=silent",
    "--ignore-missing-imports",
    "--check-untyped-defs",
    "--warn-unused-ignores",
    "--warn-redundant-casts",
    "--strict-equality",
)

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from forecast_common.files import atomic_write_text
from forecast_common.subprocess_util import RunCommand, format_process_error

IGNORED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
)
REQUIRED_SUITES: frozenset[str] = frozenset(
    {
        "backtesting/tests",
        "code_review/tests",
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
        "mutation_testing/tests",
        "quality/tests",
        "site/tests",
        "status_page/tests",
        "tools/issue_agent/tests",
        "tools/tests",
    }
)
_RAN_TESTS_RE = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
_MEMTOTAL_RE = re.compile(r"^MemTotal:\s+(\d+)\s+kB$", re.MULTILINE)


@dataclass(frozen=True)
class TestSuite:

    start_dir: str
    top_level_dir: str | None = None

    def __post_init__(self) -> None:
        if not self.start_dir or self.start_dir.startswith("/"):
            raise ValueError(f"start_dir must be a non-empty relative path: {self.start_dir!r}")
        if self.top_level_dir is not None and (
            not self.top_level_dir or self.top_level_dir.startswith("/")
        ):
            raise ValueError(f"top_level_dir must be None or relative: {self.top_level_dir!r}")

    def command(
        self,
        python_bin: str = sys.executable,
        *,
        verbose: bool = True,
        coverage: bool = False,
        modules: Sequence[str] = (),
    ) -> tuple[str, ...]:
        args = [python_bin]
        if coverage:
            args.extend(("-m", "coverage", "run", "--branch", "--parallel-mode", "--source=.", f"--omit={COVERAGE_OMIT}"))
        if modules:
            args.extend(("-m", "unittest"))
            if verbose:
                args.append("-v")
            args.extend(modules)
            return tuple(args)
        args.extend(("-m", "unittest", "discover"))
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
    root = repo_root.resolve()
    target = tests_dir.resolve()
    target.relative_to(root)
    if not (target / "__init__.py").is_file():
        return None
    cursor = target.parent
    while cursor != root and (cursor / "__init__.py").is_file():
        cursor = cursor.parent
    rel = cursor.relative_to(root).as_posix()
    return rel


def discover_suites(repo_root: Path) -> tuple[TestSuite, ...]:
    root = repo_root.resolve()
    suites: list[TestSuite] = []
    for current, dirnames, _filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _should_skip_dir(d))
        cur_path = Path(current)
        if cur_path.name != "tests":
            continue
        dirnames[:] = []
        if not _has_test_files(cur_path):
            continue
        start_dir = cur_path.relative_to(root).as_posix()
        top_level_dir = resolve_top_level_dir(root, cur_path)
        suites.append(TestSuite(start_dir=start_dir, top_level_dir=top_level_dir))
    return tuple(sorted(suites, key=lambda s: s.start_dir))


def parse_tests_run(output: str) -> int | None:
    matches = _RAN_TESTS_RE.findall(output)
    return int(matches[-1]) if matches else None


@dataclass(frozen=True)
class CoverageOutcome:

    available: bool
    reason: str | None = None
    json_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"available": self.available, "reason": self.reason, "jsonPath": self.json_path}


@dataclass(frozen=True)
class SuiteResult:

    suite: TestSuite
    returncode: int
    tests_run: int | None
    output: str
    duration_seconds: float = 0.0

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "startDir": self.suite.start_dir,
            "testsRun": self.tests_run,
            "durationSeconds": round(self.duration_seconds, 3),
            "passed": self.passed,
            "failureReason": self.failure_reason,
        }


@dataclass(frozen=True)
class RunReport:

    results: tuple[SuiteResult, ...]
    missing_required: tuple[str, ...] = ()
    coverage: CoverageOutcome | None = None

    @property
    def total_tests(self) -> int:
        return sum(r.tests_run or 0 for r in self.results)

    @property
    def total_duration_seconds(self) -> float:
        return round(sum(r.duration_seconds for r in self.results), 3)

    @property
    def failed_suites(self) -> tuple[SuiteResult, ...]:
        return tuple(r for r in self.results if not r.passed)

    @property
    def ok(self) -> bool:
        return not self.missing_required and bool(self.results) and not self.failed_suites

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "totalTests": self.total_tests,
            "totalDurationSeconds": self.total_duration_seconds,
            "missingRequired": list(self.missing_required),
            "suites": [r.to_dict() for r in self.results],
            "coverage": self.coverage.to_dict() if self.coverage is not None else None,
        }


def coverage_is_installed() -> bool:
    return importlib.util.find_spec("coverage") is not None


def default_jobs(
    *,
    cpu_count: int | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> int:
    cpus = os.cpu_count() if cpu_count is None else cpu_count
    effective_cpus = max(1, cpus or 1)
    if meminfo_path.is_file():
        match = _MEMTOTAL_RE.search(meminfo_path.read_text(encoding="utf-8", errors="ignore"))
        if match and int(match.group(1)) < LOW_MEMORY_KIB_THRESHOLD:
            return 1
    return min(DEFAULT_MAX_JOBS, effective_cpus)


def _list_test_files(repo_root: Path, suite: TestSuite) -> tuple[tuple[Path, int], ...]:
    tests_dir = (repo_root / suite.start_dir).resolve()
    if not tests_dir.is_dir():
        return ()
    items = [
        (entry, entry.stat().st_size)
        for entry in sorted(tests_dir.iterdir())
        if entry.is_file() and entry.name.startswith("test_") and entry.name.endswith(".py")
    ]
    return tuple(items)


def _to_dotted_module(file_path: Path, top_dir: Path) -> str:
    rel = file_path.relative_to(top_dir).with_suffix("")
    return ".".join(rel.parts)


def shard_suite_modules(
    suite: TestSuite,
    repo_root: Path,
    jobs: int,
    *,
    min_files: int = DEFAULT_SHARD_MIN_FILES,
    min_bytes: int = DEFAULT_SHARD_MIN_BYTES,
) -> tuple[tuple[str, ...], ...]:
    if jobs <= 1 or suite.top_level_dir is None:
        return ()
    files = _list_test_files(repo_root, suite)
    if len(files) < min_files or sum(size for _, size in files) < min_bytes:
        return ()
    shard_count = min(jobs, MAX_SUITE_SHARDS)
    top_dir = (repo_root / suite.top_level_dir).resolve()
    buckets: list[list[str]] = [[] for _ in range(shard_count)]
    totals = [0] * shard_count
    for path, size in sorted(files, key=lambda item: (-item[1], item[0].name)):
        idx = min(range(shard_count), key=lambda i: (totals[i], len(buckets[i]), i))
        buckets[idx].append(_to_dotted_module(path, top_dir))
        totals[idx] += size
    return tuple(tuple(sorted(bucket)) for bucket in buckets if bucket)


def merge_shard_results(suite: TestSuite, shards: Sequence[SuiteResult]) -> SuiteResult:
    returncode = next((r.returncode for r in shards if r.returncode != 0), 0)
    if any(r.tests_run is None for r in shards):
        tests_run: int | None = None
    elif any(r.tests_run == 0 for r in shards):
        tests_run = 0
    else:
        tests_run = sum(r.tests_run or 0 for r in shards)
    output = "\n".join(r.output.rstrip() for r in shards if r.output.strip())
    duration = sum(r.duration_seconds for r in shards)
    return SuiteResult(suite, returncode, tests_run, output, duration)


def _build_suite_env(
    repo_root: Path,
    suite: TestSuite,
    base_env: Mapping[str, str] | None,
    *,
    modules: Sequence[str],
    consolidated_targets: Sequence[str],
) -> dict[str, str] | None:
    need_pythonpath = bool(modules) and suite.top_level_dir not in (None, ".")
    if base_env is None and not need_pythonpath and not consolidated_targets:
        return None
    merged = dict(os.environ if base_env is None else base_env)
    if consolidated_targets:
        merged[CONSOLIDATED_MYPY_ENV] = ",".join(consolidated_targets)
    if need_pythonpath and suite.top_level_dir is not None:
        extra = str((repo_root / suite.top_level_dir).resolve())
        existing = merged.get("PYTHONPATH", "")
        merged["PYTHONPATH"] = f"{extra}{os.pathsep}{existing}" if existing else extra
    return merged


def run_suite(
    suite: TestSuite,
    repo_root: Path,
    *,
    python_bin: str = sys.executable,
    run_cmd: RunCommand = subprocess.run,
    verbose: bool = True,
    coverage: bool = False,
    env: Mapping[str, str] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    modules: Sequence[str] = (),
) -> SuiteResult:
    cmd = suite.command(python_bin=python_bin, verbose=verbose, coverage=coverage, modules=modules)
    start = monotonic()
    kwargs: dict[str, Any] = {
        "cwd": repo_root.resolve(),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "check": False,
    }
    if env is not None:
        kwargs["env"] = dict(env)
    proc = run_cmd(cmd, **kwargs)
    duration = max(0.0, monotonic() - start)
    output = proc.stdout or ""
    return SuiteResult(suite, proc.returncode, parse_tests_run(output), output, duration)


def _run_consolidated_mypy(
    repo_root: Path,
    *,
    python_bin: str,
    run_cmd: RunCommand,
    mypy_cache_dir: Path | None,
    monotonic: Callable[[], float],
) -> SuiteResult:
    cache_flags = (
        ("--cache-dir", str(mypy_cache_dir))
        if mypy_cache_dir is not None
        else ("--no-incremental", "--cache-dir", os.devnull)
    )
    cmd = (python_bin, "-m", "mypy", *cache_flags, *MYPY_COMMON_FLAGS, *CONSOLIDATED_MYPY_TARGETS)
    mypy_env = dict(os.environ)
    prefix = os.pathsep.join(CONSOLIDATED_MYPY_PATH)
    existing = mypy_env.get("MYPYPATH", "")
    mypy_env["MYPYPATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    start = monotonic()
    proc = run_cmd(
        cmd, cwd=repo_root.resolve(), env=mypy_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    duration = max(0.0, monotonic() - start)
    output = proc.stdout or ""
    return SuiteResult(TestSuite(CONSOLIDATED_MYPY_SUITE), proc.returncode, 1 if proc.returncode == 0 else 0, output, duration)


def select_suites(suites: Sequence[TestSuite], filters: Sequence[str]) -> tuple[TestSuite, ...]:
    if not filters:
        return tuple(suites)
    normalized = tuple(f.strip().strip("/") for f in filters if f.strip())
    selected = tuple(
        s for s in suites if any(s.start_dir == f or s.start_dir.startswith(f + "/") for f in normalized)
    )
    if not selected:
        raise ValueError(f"No test suites matched filters: {normalized!r}")
    return selected


def _finalize_coverage(
    repo_root: Path,
    cov_env: Mapping[str, str],
    out_json: Path,
    python_bin: str,
    run_cmd: RunCommand,
) -> CoverageOutcome:
    root = repo_root.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    for step, args in (
        ("combine", (python_bin, "-m", "coverage", "combine")),
        ("json", (python_bin, "-m", "coverage", "json", "-o", str(out_json))),
    ):
        proc = run_cmd(
            args, cwd=root, env=dict(cov_env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
        )
        if proc.returncode != 0:
            return CoverageOutcome(False, f"coverage {step} failed: {format_process_error(proc)}")
    return CoverageOutcome(True, None, str(out_json))


@dataclass(frozen=True)
class _WorkTask:

    slot: int
    shard_index: int
    weight: int
    suite: TestSuite
    modules: tuple[str, ...] = ()
    is_mypy: bool = False


def _estimate_suite_weight(repo_root: Path, suite: TestSuite) -> int:
    total = sum(size for _, size in _list_test_files(repo_root, suite))
    return total + (500_000 if suite.start_dir == "site/tests" else 0)


def _plan_work_tasks(
    selected: Sequence[TestSuite],
    repo_root: Path,
    jobs: int,
    consolidated_mypy: bool,
) -> tuple[list[_WorkTask], list[int]]:
    tasks: list[_WorkTask] = []
    expected_shards: list[int] = []
    for slot, suite in enumerate(selected):
        shards = shard_suite_modules(suite, repo_root, jobs)
        if shards:
            expected_shards.append(len(shards))
            weight = _estimate_suite_weight(repo_root, suite)
            for idx, mods in enumerate(shards):
                tasks.append(_WorkTask(slot, idx, weight, suite, modules=mods))
        else:
            expected_shards.append(1)
            tasks.append(_WorkTask(slot, 0, _estimate_suite_weight(repo_root, suite), suite))
    if consolidated_mypy:
        expected_shards.append(1)
        tasks.append(_WorkTask(len(selected), 0, 1_000_000, TestSuite(CONSOLIDATED_MYPY_SUITE), is_mypy=True))
    return tasks, expected_shards


@dataclass(frozen=True)
class _RunContext:

    repo_root: Path
    python_bin: str
    run_cmd: RunCommand
    verbose: bool
    coverage: bool
    base_env: Mapping[str, str] | None
    monotonic: Callable[[], float]
    on_result: Callable[[int, int, SuiteResult], None] | None
    jobs: int
    consolidated_mypy: bool
    mypy_cache_dir: Path | None

    @property
    def consolidated_targets(self) -> tuple[str, ...]:
        return CONSOLIDATED_MYPY_TARGETS if self.consolidated_mypy else ()


class _ExecutionState:

    def __init__(
        self,
        expected_shards: Sequence[int],
        on_result: Callable[[int, int, SuiteResult], None] | None,
    ) -> None:
        self._buckets: list[list[SuiteResult | None]] = [[None] * n for n in expected_shards]
        self._slots: list[SuiteResult | None] = [None] * len(expected_shards)
        self._completed = 0
        self._on_result = on_result

    def record(self, task: _WorkTask, res: SuiteResult) -> None:
        bucket = self._buckets[task.slot]
        bucket[task.shard_index] = res
        if any(item is None for item in bucket):
            return
        finished = [item for item in bucket if item is not None]
        merged = finished[0] if len(finished) == 1 else merge_shard_results(task.suite, finished)
        self._slots[task.slot] = merged
        self._completed += 1
        if self._on_result is not None:
            self._on_result(self._completed, len(self._slots), merged)

    def results(self) -> tuple[SuiteResult, ...]:
        return tuple(r for r in self._slots if r is not None)


def _run_work_task(task: _WorkTask, ctx: _RunContext) -> SuiteResult:
    if task.is_mypy:
        return _run_consolidated_mypy(
            ctx.repo_root, python_bin=ctx.python_bin, run_cmd=ctx.run_cmd,
            mypy_cache_dir=ctx.mypy_cache_dir, monotonic=ctx.monotonic,
        )
    suite_env = _build_suite_env(
        ctx.repo_root, task.suite, ctx.base_env,
        modules=task.modules, consolidated_targets=ctx.consolidated_targets,
    )
    return run_suite(
        task.suite, ctx.repo_root, python_bin=ctx.python_bin, run_cmd=ctx.run_cmd,
        verbose=ctx.verbose, coverage=ctx.coverage, env=suite_env,
        monotonic=ctx.monotonic, modules=task.modules,
    )


def _run_parallel_tasks(tasks: Sequence[_WorkTask], ctx: _RunContext, state: _ExecutionState) -> None:
    ordered = sorted(tasks, key=lambda t: (-t.weight, t.slot, t.shard_index))
    emit_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=ctx.jobs) as pool:
        future_map: dict[Future[SuiteResult], _WorkTask] = {
            pool.submit(_run_work_task, task, ctx): task for task in ordered
        }
        for future in as_completed(future_map):
            task = future_map[future]
            res = future.result()
            with emit_lock:
                state.record(task, res)


def _execute_suites(selected: Sequence[TestSuite], ctx: _RunContext) -> tuple[SuiteResult, ...]:
    tasks, expected_shards = _plan_work_tasks(selected, ctx.repo_root, ctx.jobs, ctx.consolidated_mypy)
    state = _ExecutionState(expected_shards, ctx.on_result)
    if ctx.jobs == 1:
        for task in tasks:
            state.record(task, _run_work_task(task, ctx))
        return state.results()
    _run_parallel_tasks(tasks, ctx, state)
    return state.results()


def run_all_suites(
    repo_root: Path, *, required_suites: frozenset[str] = REQUIRED_SUITES,
    filters: Sequence[str] = (), python_bin: str = sys.executable, run_cmd: RunCommand = subprocess.run,
    verbose: bool = True, coverage: bool = False, coverage_json: Path | None = None,
    has_coverage: Callable[[], bool] = coverage_is_installed, monotonic: Callable[[], float] = time.monotonic,
    on_result: Callable[[int, int, SuiteResult], None] | None = None,
    jobs: int = 1, consolidated_mypy: bool = False, mypy_cache_dir: Path | None = None,
) -> RunReport:
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs!r}")
    discovered = discover_suites(repo_root)
    missing = () if filters else tuple(sorted(required_suites - {s.start_dir for s in discovered}))
    selected = select_suites(discovered, filters)
    use_mypy = consolidated_mypy and not filters
    if coverage and has_coverage():
        with tempfile.TemporaryDirectory() as tmp:
            cov_env = {**os.environ, "COVERAGE_FILE": str(Path(tmp) / ".coverage")}
            ctx = _RunContext(repo_root, python_bin, run_cmd, verbose, True, cov_env, monotonic, on_result, jobs, use_mypy, mypy_cache_dir)
            results = _execute_suites(selected, ctx)
            outcome = _finalize_coverage(repo_root, cov_env, coverage_json or (repo_root.resolve() / "coverage.json"), python_bin, run_cmd)
        return RunReport(results, missing, outcome)
    ctx = _RunContext(repo_root, python_bin, run_cmd, verbose, False, None, monotonic, on_result, jobs, use_mypy, mypy_cache_dir)
    fallback = CoverageOutcome(False, "coverage package not installed") if coverage else None
    return RunReport(_execute_suites(selected, ctx), missing, fallback)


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
    parser.add_argument("--coverage", action="store_true", help="Collect branch coverage via coverage.py if installed.")
    parser.add_argument("--coverage-json", type=Path, default=None, help="Output path for combined coverage JSON.")
    parser.add_argument("--json-report", type=Path, default=None, help="Write structured JSON run report to path.")
    parser.add_argument("-j", "--jobs", type=int, default=None, help="Maximum concurrent test worker processes.")
    parser.add_argument("--consolidated-mypy", action="store_true", help="Run mypy once across all packages.")
    parser.add_argument("--mypy-cache-dir", type=Path, default=None, help="Incremental cache directory for mypy.")
    parser.add_argument("filters", nargs="*", help="Optional suite paths or prefixes to run.")
    return parser.parse_args(argv)


def _emit_result(out: TextIO, index: int, total: int, result: SuiteResult) -> None:
    out.write(_format_suite_result(index, total, result))
    out.flush()


def _write_json_report(path: Path | None, report: RunReport) -> None:
    if path is None:
        return
    atomic_write_text(path, json.dumps(report.to_dict(), indent=2) + "\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    stream: TextIO | None = None,
    run_cmd: RunCommand = subprocess.run,
    has_coverage: Callable[[], bool] = coverage_is_installed,
    monotonic: Callable[[], float] = time.monotonic,
) -> int:
    args, root, out = _parse_args(argv), repo_root or Path(__file__).resolve().parents[1], stream or sys.stdout
    try:
        if args.list:
            for suite in select_suites(discover_suites(root), args.filters):
                out.write(f"{suite.start_dir}: {' '.join(suite.command(verbose=not args.quiet))}\n")
            return 0
        jobs = default_jobs() if args.jobs is None else args.jobs
        report = run_all_suites(
            root, filters=args.filters, run_cmd=run_cmd, verbose=not args.quiet,
            coverage=args.coverage, coverage_json=args.coverage_json,
            has_coverage=has_coverage, monotonic=monotonic,
            on_result=lambda i, n, res: _emit_result(out, i, n, res),
            jobs=jobs, consolidated_mypy=args.consolidated_mypy, mypy_cache_dir=args.mypy_cache_dir,
        )
    except ValueError as exc:
        out.write(f"Error: {exc}\n")
        return 2
    _write_json_report(args.json_report, report)
    out.write(_format_summary(report))
    out.flush()
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
