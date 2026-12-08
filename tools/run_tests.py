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

import os
import sys
from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
)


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
