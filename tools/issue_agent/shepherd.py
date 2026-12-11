"""Approved PR landing state machine (fast-path merge, conflict resolution, CI fix).

User docs:
    shepherd = Shepherd(git_repo, gh_client, offline_runner, trust)
    result = shepherd.run(pr_state, work_cwd, main_oid)
    # result.action in ShepherdAction; result.ok indicates operational health.

Maintainer docs:
    Coordinates `ShepherdGit`, `ShepherdGitHub`, an offline `AgentRunner`
    (stripped of `GH_TOKEN`), `conflict_check.verify_trivial_merge`, and
    `shepherd_policy`. Enforces four core safety invariants:
    1. Workflow-touching PRs escalate immediately without pushing or merging.
    2. Up-to-date / clean-merge PRs use deterministic git + `gh` (0 LLM tokens).
    3. Auto-merge is disarmed before invoking `agy` and re-verified before
       pushing any non-trivial commit (aborting without pushing if disarm fails).
    4. Conflict resolutions arm auto-merge iff BOTH the deterministic verifier
       and the agent's external `verdict.json` classify the change as `trivial`.
"""
from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from issue_agent.boundaries import (
    AgentRunner,
    MergeOutcomeKind,
    ResolvedTreeState,
    RunResult,
    ShepherdGit,
    ShepherdGitHub,
)
from issue_agent.conflict_check import (
    MergeSnapshot,
    Verdict,
    has_conflict_markers,
    parse_agent_verdict,
    verify_trivial_merge,
)
from issue_agent.prompt import shepherd_ci_fix_prompt, shepherd_conflict_prompt
from issue_agent.shepherd_policy import (
    CheckStatus,
    PullRequestState,
    format_escalation_comment,
    is_workflow_path,
)
from issue_agent.thread import Trust


class ShepherdAction(Enum):
    STALE_HEAD = "stale_head"
    NOOP = "noop"
    MERGED = "merged"
    ARMED_AUTO_MERGE = "armed_auto_merge"
    UPDATED_CLEAN = "updated_clean"
    RESOLVED_TRIVIAL = "resolved_trivial"
    ESCALATED = "escalated"
    FAILED = "failed"


@dataclass(frozen=True)
class ShepherdResult:
    ok: bool
    action: ShepherdAction
    error: str = ""
    model: str | None = None
    usage: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""
    head_oid: str = ""


def _changed_from_snapshot(snapshot: MergeSnapshot, state: ResolvedTreeState) -> list[str]:
    changed = set(snapshot.conflicted_paths)
    expected = set(snapshot.clean_blobs)
    actual = set(state.blobs) - snapshot.conflicted_paths
    changed.update(actual - expected)
    changed.update(expected - actual)
    changed.update(p for p in (expected & actual) if state.blobs[p] != snapshot.clean_blobs[p])
    return sorted(changed)


def _merge_state_invalid_reason(snapshot: MergeSnapshot, state: ResolvedTreeState) -> str | None:
    if state.parents != (snapshot.ours_sha, snapshot.theirs_sha):
        return "merge commit parents do not match PR head and origin/main"
    if state.unmerged_paths:
        return f"unmerged index entries remain: {', '.join(state.unmerged_paths)}"
    for path, raw in state.resolved_texts.items():
        if b"\x00" not in raw and has_conflict_markers(raw.decode("utf-8", errors="ignore")):
            return f"leftover conflict markers in {path}"
    if any(is_workflow_path(p) for p in _changed_from_snapshot(snapshot, state)):
        return "conflict resolution touched .github/workflows/"
    return None


def _from_run(
    ok: bool, action: ShepherdAction, run: RunResult, head_oid: str, error: str = ""
) -> ShepherdResult:
    return ShepherdResult(ok, action, error or run.error, run.model, run.usage, run.output, head_oid)


class Shepherd:
    """State machine shepherding one eligible PR inside an isolated clone."""

    def __init__(
        self, git: ShepherdGit, gh: ShepherdGitHub, runner: AgentRunner, trust: Trust
    ) -> None:
        self._git, self._gh, self._runner, self._trust = git, gh, runner, trust

    def run(self, pr: PullRequestState, cwd: str, main_oid: str) -> ShepherdResult:
        head = self._git.checkout_branch(cwd, pr.head_ref)
        if head != pr.head_oid:
            return ShepherdResult(True, ShepherdAction.STALE_HEAD, head_oid=head)
        wf_files = [p for p in self._git.changed_files(cwd, f"origin/{pr.base_ref}...HEAD") if is_workflow_path(p)]
        if wf_files:
            return self._escalate_workflow(pr, head, wf_files)
        if self._git.is_ancestor(cwd, f"origin/{pr.base_ref}", "HEAD"):
            return self._handle_up_to_date(pr, cwd, head)
        return self._handle_behind(pr, cwd, main_oid)

    def _disarm_or_error(self, pr_number: int) -> str | None:
        try:
            self._gh.disable_auto_merge(pr_number)
            return None
        except Exception as exc:
            return f"disarm auto-merge failed ({type(exc).__name__})"

    def _post_escalation(
        self, pr: PullRequestState, head_oid: str, title: str,
        reasons: list[str], summary: str, changed_files: list[str],
    ) -> None:
        body = format_escalation_comment(pr.thread.number, head_oid, title, reasons, summary, changed_files)
        self._gh.comment_pr(pr.thread.number, body)

    def _escalate_workflow(self, pr: PullRequestState, head: str, wf_files: list[str]) -> ShepherdResult:
        if err := self._disarm_or_error(pr.thread.number):
            return ShepherdResult(False, ShepherdAction.FAILED, err, head_oid=head)
        self._post_escalation(
            pr, head, "touches .github/workflows/",
            ["forecast-agent[bot] lacks Workflows permission and cannot push or merge workflow edits"],
            "Manual merge is required for this PR.", wf_files,
        )
        return ShepherdResult(True, ShepherdAction.ESCALATED, head_oid=head)

    def _handle_up_to_date(self, pr: PullRequestState, cwd: str, head: str) -> ShepherdResult:
        if pr.check_status is CheckStatus.PASSED:
            self._gh.merge_pr(pr.thread.number, head)
            return ShepherdResult(True, ShepherdAction.MERGED, head_oid=head)
        if pr.check_status is CheckStatus.PENDING:
            if pr.auto_merge_enabled:
                return ShepherdResult(True, ShepherdAction.NOOP, head_oid=head)
            self._gh.enable_auto_merge(pr.thread.number, head)
            return ShepherdResult(True, ShepherdAction.ARMED_AUTO_MERGE, head_oid=head)
        return self._handle_ci_failure(pr, cwd, head)

    def _handle_behind(self, pr: PullRequestState, cwd: str, main_oid: str) -> ShepherdResult:
        if self._git.start_merge(cwd, f"origin/{pr.base_ref}") is MergeOutcomeKind.CLEAN:
            new_sha = self._git.commit_merge(cwd)
            self._git.push_branch(cwd, pr.head_ref)
            self._gh.enable_auto_merge(pr.thread.number, new_sha)
            return ShepherdResult(True, ShepherdAction.UPDATED_CLEAN, head_oid=new_sha)
        return self._handle_conflict(pr, cwd, main_oid)

    def _handle_conflict(self, pr: PullRequestState, cwd: str, main_oid: str) -> ShepherdResult:
        raise NotImplementedError
    def _handle_ci_failure(self, pr: PullRequestState, cwd: str, head: str) -> ShepherdResult:
        raise NotImplementedError
