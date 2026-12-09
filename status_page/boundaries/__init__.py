"""External I/O boundary ABCs and thin stdlib adapters for `status_page`."""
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
