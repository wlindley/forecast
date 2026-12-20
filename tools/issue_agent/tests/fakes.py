from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from issue_agent.boundaries import (
    AgentRunner,
    GhRunner,
    GitRunner,
    ManualStepGitHub,
    ManualStepSource,
    MergeOutcomeKind,
    MonotonicClock,
    ResolvedTreeState,
    RunResult,
    ShepherdGit,
    ShepherdGitHub,
    ShepherdPRSource,
    StalePullRequestError,
    SubprocessExec,
    ThreadSource,
    WorkspaceFactory,
)
from issue_agent.conflict_check import MergeSnapshot
from issue_agent.manual_step_policy import ClosedManualStepIssue
from issue_agent.post_merge_manual_step import PostMergeGitHubClient
from issue_agent.post_merge_manual_step_policy import ManualStepIssueRef, MergedPullRequest
from issue_agent.shepherd_policy import PullRequestState
from issue_agent.thread import Thread


class ModelFakeRunner(AgentRunner):

    def __init__(self, results: Mapping[str | None, RunResult]) -> None:
        self._results = dict(results)
        self.calls: list[tuple[str, str, str | None]] = []

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        self.calls.append((prompt, cwd, model))
        return self._results[model]


class SequenceFakeRunner(AgentRunner):

    def __init__(self, results: Iterable[RunResult], *, events: list[str] | None = None) -> None:
        self._results = iter(results)
        self._events = events if events is not None else []
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        del model
        with self._lock:
            self.calls.append((prompt, cwd))
            self._events.append("run")
            return next(self._results)


class FakeExec(SubprocessExec):

    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        raises: BaseException | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], str, float]] = []
        self._done: subprocess.CompletedProcess[str] = subprocess.CompletedProcess([], returncode, stdout, stderr)
        self._raises = raises

    def __call__(self, argv: list[str], cwd: str, timeout: float) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, cwd, timeout))
        if self._raises is not None:
            raise self._raises
        return self._done


class FakeGh(GhRunner):

    def __init__(
        self,
        issues: Iterable[dict[str, Any]] = (),
        prs: Iterable[dict[str, Any]] = (),
        api: Mapping[str, list[dict[str, Any]]] | None = None,
        pages: Mapping[str, list[list[dict[str, Any]]]] | None = None,
        objects: Mapping[str, dict[str, Any]] | None = None,
        closed_issues: Iterable[dict[str, Any]] = (),
        manual_step_issues: Iterable[dict[str, Any]] = (),
    ) -> None:
        self.issues, self.prs = issues, prs
        self.closed_issues, self.manual_step_issues = closed_issues, manual_step_issues
        self.calls: list[list[str]] = []
        self.pages = {path: [items] for path, items in (api or {}).items()} | dict(pages or {})
        self.objects = dict(objects or {})

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        if args[0] == "api":
            if "--method" in args:
                return "{}"
            path = args[-1].split("?")[0]
            if "--slurp" not in args:
                return json.dumps(self.objects.get(path, {}))
            return json.dumps(self.pages.get(path, [[]]))
        if args[0] == "issue":
            if "--state" in args and args[args.index("--state") + 1] == "closed":
                return json.dumps(list(self.closed_issues))
            if "--label" in args:
                return json.dumps(list(self.manual_step_issues))
            return json.dumps(list(self.issues))
        return json.dumps(list(self.prs))


class ScriptedGh(GhRunner):

    def __init__(self, outcomes: Iterable[str | BaseException] = ()) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[str]] = []
        self.comment_bodies: list[str] = []

    def __call__(self, args: list[str]) -> str:
        self.calls.append(list(args))
        if "--body-file" in args:
            idx = args.index("--body-file")
            self.comment_bodies.append(Path(args[idx + 1]).read_text(encoding="utf-8"))
        if not self._outcomes:
            return ""
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeGit(GitRunner):

    def __init__(
        self,
        *,
        origin: str = "https://github.com/wlindley/forecast.git",
        config: Mapping[str, str] | None = None,
        fail_on: list[str] | None = None,
        config_rc: Mapping[str, int] | None = None,
    ) -> None:
        self.origin = origin
        self.config = dict(config or {})
        self.fail_on = fail_on
        self.config_rc = dict(config_rc or {})
        self.calls: list[tuple[list[str], str | None, Mapping[str, str] | None]] = []

    def __call__(
        self,
        argv: list[str],
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), cwd, env))
        if self.fail_on and argv[:len(self.fail_on)] == list(self.fail_on):
            return subprocess.CompletedProcess(argv, 128, "", "boom")
        if argv == ["remote", "get-url", "origin"]:
            return subprocess.CompletedProcess(argv, 0, self.origin + "\n", "")
        if argv[:3] == ["config", "--local", "--get"]:
            key = argv[3]
            if key in self.config_rc:
                return subprocess.CompletedProcess(argv, self.config_rc[key], "", "err")
            if key in self.config:
                return subprocess.CompletedProcess(argv, 0, self.config[key] + "\n", "")
            return subprocess.CompletedProcess(argv, 1, "", "")
        if argv[:2] == ["clone", "--local"]:
            Path(argv[3]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(argv, 0, "", "")


class FakeClock(MonotonicClock):

    def __init__(self, initial: float = 0.0) -> None:
        self._now = initial
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def set(self, value: float) -> None:
        with self._lock:
            self._now = value


class FakeWorkspace(WorkspaceFactory):

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.opened: list[str] = []
        self.closed: list[str] = []

    @contextmanager
    def open(self, thread_id: str) -> Iterator[str]:
        path = f"/work/{thread_id}"
        with self._lock:
            self.opened.append(path)
        try:
            yield path
        finally:
            with self._lock:
                self.closed.append(path)


class FakeSource(ThreadSource):

    def __init__(
        self,
        threads: Iterable[Thread],
        *,
        events: list[str] | None = None,
        fail_ack: Iterable[int] = frozenset(),
        polls: Iterable[list[Thread] | Exception] | None = None,
    ) -> None:
        self._threads = list(threads)
        self._polls = list(polls) if polls is not None else None
        self._poll_idx = 0
        self._events = events if events is not None else []
        self._fail_ack = set(fail_ack)
        self.acked: list[int] = []
        self.poll_count = 0

    def pending(self) -> list[Thread]:
        self.poll_count += 1
        if self._polls is not None:
            idx = min(self._poll_idx, len(self._polls) - 1)
            self._poll_idx += 1
            item = self._polls[idx]
            if isinstance(item, Exception):
                raise item
            return list(item)
        return list(self._threads)

    def acknowledge(self, thread: Thread) -> None:
        self._events.append(f"ack:{thread.number}")
        if thread.number in self._fail_ack:
            raise RuntimeError("secret error body should not leak")
        self.acked.append(thread.number)


class SlowFakeRunner(AgentRunner):

    def __init__(self, delay_s: float = 0.05) -> None:
        self._delay_s = delay_s
        self._event = threading.Event()

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        del prompt, cwd, model
        self._event.wait(timeout=self._delay_s)
        return RunResult(True)


class VerdictFakeRunner(AgentRunner):

    def __init__(
        self,
        result: RunResult = RunResult(True, model="sonnet"),
        verdict_payload: str | None = None,
    ) -> None:
        self._result = result
        self._verdict_payload = verdict_payload
        self.calls: list[tuple[str, str]] = []

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        del model
        self.calls.append((prompt, cwd))
        if self._verdict_payload is not None:
            for token in prompt.split("`"):
                if token.endswith("verdict.json"):
                    Path(token).write_text(self._verdict_payload, encoding="utf-8")
                    break
        return self._result


class FakeShepherdGit(ShepherdGit):

    def __init__(
        self,
        *,
        head_oid: str = "a" * 40,
        up_to_date: bool = True,
        changed: tuple[str, ...] = ("app.py",),
        merge_outcome: MergeOutcomeKind = MergeOutcomeKind.CLEAN,
        snapshot: MergeSnapshot | None = None,
        resolved_state: ResolvedTreeState | None = None,
        commit_sha: str | None = "d" * 40,
        missing_branch: bool = False,
    ) -> None:
        self.head_oid = head_oid
        self.up_to_date = up_to_date
        self.changed = changed
        self.merge_outcome = merge_outcome
        self.snapshot = snapshot
        self.resolved_state = resolved_state
        self.commit_sha = commit_sha
        self.missing_branch = missing_branch
        self.pushed: list[str] = []
        self.aborted = 0
        self.commits: list[str] = []

    def checkout_branch(self, cwd: str, branch: str) -> str:
        del cwd
        if self.missing_branch:
            raise StalePullRequestError(f"missing origin/{branch}")
        return self.head_oid

    def is_ancestor(self, cwd: str, ancestor: str, descendant: str) -> bool:
        del cwd, ancestor, descendant
        return self.up_to_date

    def changed_files(self, cwd: str, rev_range: str) -> tuple[str, ...]:
        del cwd, rev_range
        return self.changed

    def start_merge(self, cwd: str, target_ref: str) -> MergeOutcomeKind:
        del cwd, target_ref
        return self.merge_outcome

    def snapshot_merge(self, cwd: str, ours_sha: str, theirs_sha: str) -> MergeSnapshot:
        del cwd, ours_sha, theirs_sha
        assert self.snapshot is not None
        return self.snapshot

    def inspect_resolution(
        self,
        cwd: str,
        conflicted_paths: frozenset[str],
        clean_blobs: Mapping[str, tuple[str, str]] | None = None,
    ) -> ResolvedTreeState:
        del cwd, conflicted_paths, clean_blobs
        assert self.resolved_state is not None
        return self.resolved_state

    def commit_merge(self, cwd: str) -> str:
        del cwd
        assert self.commit_sha is not None
        self.commits.append("merge")
        return self.commit_sha

    def commit_all(self, cwd: str, message: str) -> str | None:
        del cwd
        if self.commit_sha is None:
            return None
        self.commits.append(message)
        return self.commit_sha

    def abort_merge(self, cwd: str) -> None:
        del cwd
        self.aborted += 1

    def push_branch(self, cwd: str, branch: str) -> None:
        del cwd
        self.pushed.append(branch)


class FakeShepherdGitHub(ShepherdGitHub):

    def __init__(
        self,
        *,
        fail_disable_on: frozenset[int] = frozenset(),
        job_log: str = "FAIL: test_x",
        stale_merge: bool = False,
        stale_enable: bool = False,
    ) -> None:
        self._fail_disable_on = fail_disable_on
        self._job_log = job_log
        self._stale_merge = stale_merge
        self._stale_enable = stale_enable
        self.approved: list[tuple[int, str]] = []
        self.merged: list[tuple[int, str]] = []
        self.auto_enabled: list[tuple[int, str]] = []
        self.auto_disabled: list[int] = []
        self.comments: list[tuple[int, str]] = []
        self.events: list[str] = []

    def approve_pr(self, number: int, body: str) -> None:
        self.approved.append((number, body))
        self.events.append(f"approve:{number}")

    def merge_pr(self, number: int, head_oid: str) -> None:
        self.events.append(f"merge:{number}")
        if self._stale_merge:
            raise StalePullRequestError(f"stale merge {number}")
        self.merged.append((number, head_oid))

    def enable_auto_merge(self, number: int, head_oid: str) -> None:
        self.events.append(f"enable:{number}")
        if self._stale_enable:
            raise StalePullRequestError(f"stale enable {number}")
        self.auto_enabled.append((number, head_oid))

    def disable_auto_merge(self, number: int) -> None:
        call_idx = len(self.auto_disabled) + 1
        self.auto_disabled.append(number)
        self.events.append(f"disable:{number}")
        if call_idx in self._fail_disable_on:
            raise RuntimeError("disarm API failure")

    def comment_pr(self, number: int, body: str) -> None:
        self.comments.append((number, body))
        self.events.append(f"comment:{number}")

    def fetch_failed_job_log(self, check_run_id: int, *, max_lines: int = 200, max_bytes: int = 12_288) -> str:
        del check_run_id, max_lines, max_bytes
        return self._job_log


class FakeShepherdPRSource(ShepherdPRSource):

    def __init__(
        self,
        states: Iterable[PullRequestState] = (),
        main_oid: str = "m" * 40,
        *,
        polls: Iterable[list[PullRequestState]] | None = None,
    ) -> None:
        self._states = list(states)
        self._polls = list(polls) if polls is not None else None
        self._idx = 0
        self._main_oid = main_oid
        self.calls = 0

    def pull_request_states(self) -> list[PullRequestState]:
        self.calls += 1
        if self._polls is not None:
            item = self._polls[min(self._idx, len(self._polls) - 1)]
            self._idx += 1
            return list(item)
        return list(self._states)

    def main_head_oid(self) -> str:
        return self._main_oid


class FakeManualStepGitHub(ManualStepGitHub):

    def __init__(
        self,
        *,
        fail_reopen: bool = False,
        existing_by_source: Mapping[str, int] | None = None,
        next_issue_number: int = 300,
    ) -> None:
        self._fail_reopen = fail_reopen
        self._existing = dict(existing_by_source or {})
        self._next = next_issue_number
        self.comments: list[tuple[int, str]] = []
        self.reopened: list[int] = []
        self.created: list[tuple[str, str, str]] = []
        self.events: list[str] = []

    def comment_issue(self, number: int, body: str) -> None:
        self.comments.append((number, body))
        self.events.append(f"comment:{number}")

    def reopen_issue(self, number: int) -> None:
        self.reopened.append(number)
        self.events.append(f"reopen:{number}")
        if self._fail_reopen:
            raise RuntimeError("reopen failed")

    def open_manual_step_issue_for_source(self, source_ref: str) -> int | None:
        return self._existing.get(source_ref)

    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int:
        num = self._next
        self._next += 1
        self.created.append((title, body, assignee))
        self.events.append(f"create:{num}")
        return num


class FakeManualStepSource(ManualStepSource):

    def __init__(
        self,
        issues: Iterable[ClosedManualStepIssue] = (),
        *,
        polls: Iterable[list[ClosedManualStepIssue] | Exception] | None = None,
    ) -> None:
        self._issues = list(issues)
        self._polls = list(polls) if polls is not None else None
        self._idx = 0
        self.calls = 0

    def closed_manual_step_issues(self) -> list[ClosedManualStepIssue]:
        self.calls += 1
        if self._polls is not None:
            item = self._polls[min(self._idx, len(self._polls) - 1)]
            self._idx += 1
            if isinstance(item, Exception):
                raise item
            return list(item)
        return list(self._issues)


class FakePostMergeGitHub(PostMergeGitHubClient):

    def __init__(
        self,
        *,
        pr: MergedPullRequest,
        issues: tuple[ManualStepIssueRef, ...] = (),
        next_issue_number: int = 300,
    ) -> None:
        self._pr = pr
        self._issues = issues
        self._next = next_issue_number
        self.calls: list[str] = []
        self.created: list[tuple[str, str, str]] = []
        self.comments: list[tuple[int, str]] = []
        self.label_ensured = False

    def fetch_pr(self, pr_number: int) -> MergedPullRequest:
        self.calls.append(f"pr:{pr_number}")
        return self._pr

    def fetch_manual_step_issues(self) -> tuple[ManualStepIssueRef, ...]:
        self.calls.append("issues")
        return self._issues

    def ensure_manual_step_label(self) -> None:
        self.label_ensured = True
        self.calls.append("label")

    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int:
        num = self._next
        self._next += 1
        self.created.append((title, body, assignee))
        self.calls.append(f"create:{num}")
        return num

    def comment_pr(self, pr_number: int, body: str) -> None:
        self.comments.append((pr_number, body))
        self.calls.append(f"comment:{pr_number}")
