"""External I/O boundary ABCs, protocols, and thin stdlib adapters for `status_page`.

User docs:
    Import `GitReader`, `GitHistoryReader`, `HistoryStore`, `HttpFetcher`,
    `SubprocessRunner`, `TestSuiteRunner`, and their stdlib/subprocess
    implementations from `status_page.boundaries` when wiring collectors or
    writing boundary fakes in unit tests.

Maintainer docs:
    Package facade re-exporting all external I/O boundary interfaces and
    adapters so callers avoid deep imports into individual boundary modules.
"""
from __future__ import annotations

from status_page.boundaries.git import GitReader, GitReadError, SubprocessGitReader
from status_page.boundaries.git_history import GitHistoryReader, SubprocessGitHistoryReader
from status_page.boundaries.history import HistoryStore, HistoryStoreError
from status_page.boundaries.http import (
    DEFAULT_MAX_RESPONSE_BYTES,
    HttpFetcher,
    HttpFetchError,
    UrllibHttpFetcher,
    validate_loopback_url,
)
from status_page.boundaries.ops import (
    DEFAULT_AGENT_LOG_DIR,
    DEFAULT_RELEASE_JSON_PATH,
    AgentRunRecord,
    CodeReviewSpendRecord,
    DeployReleaseSnapshot,
    LiveOpsDataReader,
    OpsDataReader,
    OpsQuotaSnapshot,
    WorkflowRunRecord,
    parse_ops_quota_json,
)
from status_page.boundaries.subprocess_runner import SubprocessRunner
from status_page.boundaries.test_runner import SubprocessTestSuiteRunner, TestSuiteRunner

__all__ = (
    "AgentRunRecord",
    "CodeReviewSpendRecord",
    "DEFAULT_AGENT_LOG_DIR",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_RELEASE_JSON_PATH",
    "DeployReleaseSnapshot",
    "GitHistoryReader",
    "GitReadError",
    "GitReader",
    "HistoryStore",
    "HistoryStoreError",
    "HttpFetchError",
    "HttpFetcher",
    "LiveOpsDataReader",
    "OpsDataReader",
    "OpsQuotaSnapshot",
    "SubprocessGitHistoryReader",
    "SubprocessGitReader",
    "SubprocessRunner",
    "SubprocessTestSuiteRunner",
    "TestSuiteRunner",
    "UrllibHttpFetcher",
    "WorkflowRunRecord",
    "parse_ops_quota_json",
    "validate_loopback_url",
)
