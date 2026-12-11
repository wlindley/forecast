"""External I/O boundary ABCs and thin stdlib adapters for `status_page`.

User docs:
    Import `GitReader`, `GitHistoryReader`, `TestSuiteRunner`, and their
    subprocess implementations from `status_page.boundaries` when wiring
    collectors or writing boundary fakes in unit tests.

Maintainer docs:
    Package facade re-exporting all external I/O boundary interfaces and
    adapters so callers avoid deep imports into individual boundary modules.
"""
from __future__ import annotations

from status_page.boundaries.git import GitReader, GitReadError, SubprocessGitReader
from status_page.boundaries.git_history import GitHistoryReader, SubprocessGitHistoryReader
from status_page.boundaries.test_runner import SubprocessTestSuiteRunner, TestSuiteRunner

__all__ = (
    "GitHistoryReader",
    "GitReadError",
    "GitReader",
    "SubprocessGitHistoryReader",
    "SubprocessGitReader",
    "SubprocessTestSuiteRunner",
    "TestSuiteRunner",
)
