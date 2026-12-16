from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from issue_agent.boundaries import (
    AgentRunner,
    ManualStepGitHub,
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
from issue_agent.manual_step_policy import format_manual_step_issue_body
from issue_agent.prompt import shepherd_ci_fix_prompt, shepherd_conflict_prompt
from issue_agent.shepherd_policy import (
    CheckStatus,
    PullRequestState,
    format_countersign_body,
    format_escalation_comment,
    has_bot_github_approval,
    is_owner_authored,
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

    def __init__(
        self,
        git: ShepherdGit,
        gh: ShepherdGitHub,
        runner: AgentRunner,
        trust: Trust,
        *,
        manual_steps: ManualStepGitHub | None = None,
    ) -> None:
        self._git, self._gh, self._runner, self._trust = git, gh, runner, trust
        self._manual_steps = manual_steps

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

    def _ensure_workflow_manual_step(self, pr: PullRequestState, head: str, wf_files: list[str]) -> int | None:
        if self._manual_steps is None:
            return None
        source_ref = f"#{pr.thread.number}"
        if (existing := self._manual_steps.open_manual_step_issue_for_source(source_ref)) is not None:
            return existing
        files_md = "\n".join(f"- `{p}`" for p in wf_files)
        steps_md = (
            f"PR {source_ref} modifies workflow files:\n{files_md}\n\n"
            f"Review and merge manually:\n```bash\ngh pr diff {pr.thread.number}\n"
            f"gh pr merge {pr.thread.number} --merge --match-head-commit {head}\n```"
        )
        verification_md = (
            f"- `gh pr view {pr.thread.number} --json state --jq .state` returns `MERGED`.\n"
            f"- `git fetch origin && git merge-base --is-ancestor {head} origin/{pr.base_ref}` exits 0."
        )
        summary = f"merge PR {source_ref} (touches .github/workflows/)"
        body = format_manual_step_issue_body(summary, steps_md, verification_md, source_ref=source_ref)
        return self._manual_steps.create_manual_step_issue(f"Manual steps: {summary}", body, self._trust.owner)

    def _escalate_workflow(self, pr: PullRequestState, head: str, wf_files: list[str]) -> ShepherdResult:
        if err := self._disarm_or_error(pr.thread.number):
            return ShepherdResult(False, ShepherdAction.FAILED, err, head_oid=head)
        issue_num = self._ensure_workflow_manual_step(pr, head, wf_files)
        summary = "Manual merge is required for this PR."
        if issue_num is not None:
            summary = f"Manual merge is required for this PR (see manual-step issue #{issue_num})."
        self._post_escalation(
            pr, head, "touches .github/workflows/",
            ["forecast-agent[bot] lacks Workflows permission and cannot push or merge workflow edits"],
            summary, wf_files,
        )
        return ShepherdResult(True, ShepherdAction.ESCALATED, head_oid=head)

    def _ensure_countersigned(self, pr: PullRequestState) -> bool:
        if not is_owner_authored(pr, self._trust.owner) or has_bot_github_approval(pr, self._trust):
            return False
        body = format_countersign_body(pr.thread.number, self._trust.owner)
        self._gh.approve_pr(pr.thread.number, body)
        return True

    def _handle_up_to_date(self, pr: PullRequestState, cwd: str, head: str) -> ShepherdResult:
        if pr.check_status is CheckStatus.PASSED:
            self._ensure_countersigned(pr)
            self._gh.merge_pr(pr.thread.number, head)
            return ShepherdResult(True, ShepherdAction.MERGED, head_oid=head)
        if pr.check_status is CheckStatus.PENDING:
            countersigned = self._ensure_countersigned(pr)
            if pr.auto_merge_enabled:
                action = ShepherdAction.ARMED_AUTO_MERGE if countersigned else ShepherdAction.NOOP
                return ShepherdResult(True, action, head_oid=head)
            self._gh.enable_auto_merge(pr.thread.number, head)
            return ShepherdResult(True, ShepherdAction.ARMED_AUTO_MERGE, head_oid=head)
        return self._handle_ci_failure(pr, cwd, head)

    def _handle_behind(self, pr: PullRequestState, cwd: str, main_oid: str) -> ShepherdResult:
        if self._git.start_merge(cwd, f"origin/{pr.base_ref}") is MergeOutcomeKind.CLEAN:
            new_sha = self._git.commit_merge(cwd)
            self._git.push_branch(cwd, pr.head_ref)
            self._ensure_countersigned(pr)
            self._gh.enable_auto_merge(pr.thread.number, new_sha)
            return ShepherdResult(True, ShepherdAction.UPDATED_CLEAN, head_oid=new_sha)
        return self._handle_conflict(pr, cwd, main_oid)

    def _handle_conflict(self, pr: PullRequestState, cwd: str, main_oid: str) -> ShepherdResult:
        if err := self._disarm_or_error(pr.thread.number):
            self._git.abort_merge(cwd)
            return ShepherdResult(False, ShepherdAction.FAILED, err, head_oid=pr.head_oid)
        snapshot = self._git.snapshot_merge(cwd, pr.head_oid, main_oid)
        if wf := sorted(p for p in snapshot.conflicted_paths if is_workflow_path(p)):
            self._git.abort_merge(cwd)
            return self._escalate_workflow(pr, pr.head_oid, wf)
        with tempfile.TemporaryDirectory(prefix="shepherd-verdict-") as tmp:
            verdict_path = Path(tmp) / "verdict.json"
            prompt = shepherd_conflict_prompt(pr, self._trust, sorted(snapshot.conflicted_paths), verdict_path)
            run_res = self._runner.run(prompt, cwd)
            return self._finalize_conflict(pr, cwd, snapshot, run_res, verdict_path)

    def _finalize_conflict(
        self, pr: PullRequestState, cwd: str, snapshot: MergeSnapshot,
        run_res: RunResult, verdict_path: Path,
    ) -> ShepherdResult:
        if not run_res.ok:
            self._git.abort_merge(cwd)
            self._post_escalation(
                pr, pr.head_oid, "merge conflict resolution failed",
                ["offline conflict-resolution agent did not succeed"],
                "Manual conflict resolution is needed.", sorted(snapshot.conflicted_paths),
            )
            return _from_run(False, ShepherdAction.ESCALATED, run_res, pr.head_oid)
        state = self._commit_and_inspect_conflict(cwd, snapshot)
        if isinstance(state, str):
            self._git.abort_merge(cwd)
            self._post_escalation(
                pr, pr.head_oid, "unresolved merge conflict",
                [state], "Conflict could not be committed cleanly.", sorted(snapshot.conflicted_paths),
            )
            return _from_run(True, ShepherdAction.ESCALATED, run_res, pr.head_oid)
        return self._classify_and_push_conflict(pr, cwd, snapshot, state, run_res, verdict_path)

    def _commit_and_inspect_conflict(self, cwd: str, snapshot: MergeSnapshot) -> ResolvedTreeState | str:
        try:
            self._git.commit_merge(cwd)
            state = self._git.inspect_resolution(cwd, snapshot.conflicted_paths, snapshot.clean_blobs)
        except Exception as exc:
            return f"failed to commit resolved merge ({type(exc).__name__})"
        return _merge_state_invalid_reason(snapshot, state) or state

    def _classify_and_push_conflict(
        self, pr: PullRequestState, cwd: str, snapshot: MergeSnapshot,
        state: ResolvedTreeState, run_res: RunResult, verdict_path: Path,
    ) -> ShepherdResult:
        det = verify_trivial_merge(
            snapshot, state.blobs, state.resolved_texts, clean_before_texts=state.clean_before_texts
        )
        verdict = parse_agent_verdict(verdict_path)
        if det.is_trivial and not state.untracked_files and verdict.verdict is Verdict.TRIVIAL:
            self._git.push_branch(cwd, pr.head_ref)
            self._ensure_countersigned(pr)
            self._gh.enable_auto_merge(pr.thread.number, state.head_oid)
            return _from_run(True, ShepherdAction.RESOLVED_TRIVIAL, run_res, state.head_oid)
        if err := self._disarm_or_error(pr.thread.number):
            return _from_run(False, ShepherdAction.FAILED, run_res, pr.head_oid, error=err)
        self._git.push_branch(cwd, pr.head_ref)
        reasons = list(det.reasons)
        if state.untracked_files:
            reasons.append(f"untracked files left in workspace: {', '.join(state.untracked_files)}")
        if verdict.verdict is Verdict.SIGNIFICANT:
            reasons.append("agent classified resolution as significant")
        self._post_escalation(
            pr, state.head_oid, "non-trivial merge conflict resolution",
            reasons, verdict.summary, _changed_from_snapshot(snapshot, state),
        )
        return _from_run(True, ShepherdAction.ESCALATED, run_res, state.head_oid)

    def _fetch_failure_log(self, pr: PullRequestState) -> str:
        if pr.failed_check_run_id is None:
            return "(failed check run ID unavailable)"
        try:
            return self._gh.fetch_failed_job_log(pr.failed_check_run_id)
        except Exception as exc:
            return f"(could not fetch CI job log: {type(exc).__name__})"

    def _handle_ci_failure(self, pr: PullRequestState, cwd: str, head: str) -> ShepherdResult:
        if err := self._disarm_or_error(pr.thread.number):
            return ShepherdResult(False, ShepherdAction.FAILED, err, head_oid=head)
        failure_log = self._fetch_failure_log(pr)
        with tempfile.TemporaryDirectory(prefix="shepherd-verdict-") as tmp:
            verdict_path = Path(tmp) / "verdict.json"
            prompt = shepherd_ci_fix_prompt(pr, self._trust, failure_log, verdict_path)
            run_res = self._runner.run(prompt, cwd)
            return self._finalize_ci_fix(pr, cwd, head, run_res, verdict_path)

    def _finalize_ci_fix(
        self, pr: PullRequestState, cwd: str, head: str, run_res: RunResult, verdict_path: Path
    ) -> ShepherdResult:
        if not run_res.ok:
            self._post_escalation(
                pr, head, "unit-tests check failed",
                ["offline CI-fix agent did not succeed"], "Manual fix is required.", [],
            )
            return _from_run(False, ShepherdAction.ESCALATED, run_res, head)
        summary = parse_agent_verdict(verdict_path).summary
        new_sha = self._git.commit_all(cwd, f"Fix unit-tests failure on PR #{pr.thread.number}")
        if new_sha is None:
            self._post_escalation(
                pr, head, "unit-tests check failed with no fix committed",
                ["agent made no repository changes"], summary, [],
            )
            return _from_run(True, ShepherdAction.ESCALATED, run_res, head)
        return self._push_and_escalate_ci_fix(pr, cwd, head, new_sha, run_res, summary)

    def _push_and_escalate_ci_fix(
        self, pr: PullRequestState, cwd: str, head: str, new_sha: str, run_res: RunResult, summary: str
    ) -> ShepherdResult:
        changed = list(self._git.changed_files(cwd, f"{head}..{new_sha}"))
        if any(is_workflow_path(p) for p in changed):
            self._post_escalation(
                pr, head, "CI fix touched .github/workflows/",
                ["CI fix attempted to modify workflow files and was not pushed"], summary, changed,
            )
            return _from_run(True, ShepherdAction.ESCALATED, run_res, head)
        if err := self._disarm_or_error(pr.thread.number):
            return _from_run(False, ShepherdAction.FAILED, run_res, head, error=err)
        self._git.push_branch(cwd, pr.head_ref)
        self._post_escalation(
            pr, new_sha, "unit-tests failure fixed (requires re-review)",
            ["required unit-tests check failed and required code changes"], summary, changed,
        )
        return _from_run(True, ShepherdAction.ESCALATED, run_res, new_sha)
