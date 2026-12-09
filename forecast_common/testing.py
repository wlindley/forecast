"""Shared test fakes and CI contract helpers (`FakeClock`, `mypy`, `shellcheck`).

User docs:
    Import `FakeClock` in unit tests instead of rewriting clock fakes per
    package. Use `assert_mypy_passes` in `<pkg>/tests/test_typecheck.py` and
    `assert_bash_syntax_and_shellcheck` in `infra/*/tests/` to enforce uniform
    static analysis flags and fail-loud missing-binary checks.

Maintainer docs:
    Depends only on `forecast_common.clock`, `forecast_common.subprocess_util`,
    and Python stdlib. Never imported by production runtime modules.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import unittest
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from forecast_common.clock import Clock, require_utc
from forecast_common.subprocess_util import RunCommand, format_process_error

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

MYPY_FLAGS: tuple[str, ...] = (
    "--no-incremental",
    "--cache-dir",
    os.devnull,
    "--follow-imports=silent",
    "--ignore-missing-imports",
    "--check-untyped-defs",
    "--warn-unused-ignores",
    "--warn-redundant-casts",
    "--strict-equality",
)


class FakeClock(Clock):
    """Deterministic UTC `Clock` fake with explicit `advance` and `set`."""

    def __init__(self, start_utc: datetime) -> None:
        self._now = require_utc(start_utc, "start_utc")

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"seconds must be a finite non-negative number, got {seconds!r}")
        self._now = self._now + timedelta(seconds=float(seconds))
        return self._now

    def set(self, when_utc: datetime) -> None:
        self._now = require_utc(when_utc, "when_utc")


def _normalize_targets(target: str | Sequence[str]) -> tuple[str, ...]:
    targets = (target,) if isinstance(target, str) else tuple(target)
    if not targets:
        raise ValueError("target must specify at least one mypy path")
    return targets


def _build_mypy_env(mypypath: str | None) -> dict[str, str] | None:
    if mypypath is None:
        return None
    existing = os.environ.get("MYPYPATH", "")
    combined = f"{mypypath}{os.pathsep}{existing}" if existing else mypypath
    return {**os.environ, "MYPYPATH": combined}


def assert_mypy_passes(
    case: unittest.TestCase,
    target: str | Sequence[str],
    *,
    repo_root: Path | None = None,
    mypypath: str | None = None,
    run_cmd: RunCommand = subprocess.run,
) -> None:
    """Assert `python -m mypy` passes on `target` using canonical repository flags."""
    targets = _normalize_targets(target)
    cwd = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    cmd = [sys.executable, "-m", "mypy", *MYPY_FLAGS, *targets]
    proc = run_cmd(cmd, cwd=cwd, env=_build_mypy_env(mypypath), capture_output=True, text=True, check=False)
    output = (proc.stdout + proc.stderr).strip() or format_process_error(proc)
    case.assertEqual(proc.returncode, 0, f"mypy failed:\n{output}")


def assert_bash_syntax_and_shellcheck(
    case: unittest.TestCase,
    scripts: Sequence[Path | str],
    *,
    script_dir: Path | None = None,
    run_cmd: RunCommand = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> None:
    """Assert `bash -n` and `shellcheck -x` pass on `scripts` (skips loudly if absent)."""
    paths = tuple(Path(s) for s in scripts)
    if not paths:
        raise ValueError("scripts must be non-empty")
    for script in paths:
        proc = run_cmd(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        case.assertEqual(proc.returncode, 0, f"bash -n {script}: {format_process_error(proc)}")
    if which("shellcheck") is None:
        # Never silently pass when shellcheck is absent; surface an explicit skip.
        case.skipTest("shellcheck binary is not installed")
    for script in paths:
        cwd = Path(script_dir) if script_dir is not None else script.parent
        proc = run_cmd(["shellcheck", "-x", script.name], cwd=cwd, capture_output=True, text=True, check=False)
        case.assertEqual(proc.returncode, 0, f"shellcheck {script.name}:\n{format_process_error(proc)}")
