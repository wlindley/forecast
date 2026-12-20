from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ContextManager, Protocol

from issue_agent.conflict_check import MergeSnapshot
from issue_agent.manual_step_policy import ClosedManualStepIssue
from issue_agent.shepherd_policy import PullRequestState
from issue_agent.thread import Thread

EnvFactory = Callable[[], Mapping[str, str]]


@dataclass(frozen=True)
class RunResult:
    ok: bool
    error: str = ""
    usage: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""
    model: str | None = None


class AgentRunner(Protocol):
    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult: ...


class SubprocessExec(Protocol):
    def __call__(self, argv: list[str], cwd: str, timeout: float) -> subprocess.CompletedProcess[Any]: ...


class GhRunner(Protocol):
    def __call__(self, args: list[str]) -> str: ...


class GitRunner(Protocol):
    def __call__(
        self,
        argv: list[str],
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[Any]: ...


class WorkspaceFactory(Protocol):
    def open(self, thread_id: str) -> ContextManager[str]: ...


class ThreadSource(Protocol):
    def pending(self) -> list[Thread]: ...
    def acknowledge(self, thread: Thread) -> None: ...


class MonotonicClock(Protocol):
    def __call__(self) -> float: ...


class MergeOutcomeKind(Enum):
    CLEAN = "clean"
    CONFLICT = "conflict"


class StalePullRequestError(Exception):
    pass


@dataclass(frozen=True)
class ResolvedTreeState:
    head_oid: str
    parents: tuple[str, ...]
    blobs: Mapping[str, tuple[str, str]]
    resolved_texts: Mapping[str, bytes]
    untracked_files: tuple[str, ...]
    unmerged_paths: tuple[str, ...]
    clean_before_texts: Mapping[str, bytes] = field(default_factory=dict)


class ShepherdGit(Protocol):
    def checkout_branch(self, cwd: str, branch: str) -> str: ...
    def is_ancestor(self, cwd: str, ancestor: str, descendant: str) -> bool: ...
    def changed_files(self, cwd: str, rev_range: str) -> tuple[str, ...]: ...
    def start_merge(self, cwd: str, target_ref: str) -> MergeOutcomeKind: ...
    def snapshot_merge(self, cwd: str, ours_sha: str, theirs_sha: str) -> MergeSnapshot: ...
    def inspect_resolution(
        self,
        cwd: str,
        conflicted_paths: frozenset[str],
        clean_blobs: Mapping[str, tuple[str, str]] | None = None,
    ) -> ResolvedTreeState: ...
    def commit_merge(self, cwd: str) -> str: ...
    def commit_all(self, cwd: str, message: str) -> str | None: ...
    def abort_merge(self, cwd: str) -> None: ...
    def push_branch(self, cwd: str, branch: str) -> None: ...


class ShepherdGitHub(Protocol):
    def approve_pr(self, number: int, body: str) -> None: ...
    def merge_pr(self, number: int, head_oid: str) -> None: ...
    def enable_auto_merge(self, number: int, head_oid: str) -> None: ...
    def disable_auto_merge(self, number: int) -> None: ...
    def comment_pr(self, number: int, body: str) -> None: ...
    def fetch_failed_job_log(self, check_run_id: int, *, max_lines: int = 200, max_bytes: int = 12_288) -> str: ...


class ShepherdPRSource(Protocol):
    def pull_request_states(self) -> list[PullRequestState]: ...
    def main_head_oid(self) -> str: ...


class ManualStepSource(Protocol):
    def closed_manual_step_issues(self) -> list[ClosedManualStepIssue]: ...


class ManualStepGitHub(Protocol):
    def comment_issue(self, number: int, body: str) -> None: ...
    def reopen_issue(self, number: int) -> None: ...
    def open_manual_step_issue_for_source(self, source_ref: str) -> int | None: ...
    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int: ...
