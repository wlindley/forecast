from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from issue_agent.boundaries import AgentRunner, ManualStepGitHub, RunResult
from issue_agent.manual_step_policy import (
    ClosedManualStepIssue,
    ManualStepVerdict,
    VerificationVerdict,
    format_verification_comment,
    format_verification_error_comment,
    parse_verification_verdict,
)
from issue_agent.prompt import manual_step_verifier_prompt
from issue_agent.thread import Trust


class VerifyAction(Enum):
    PASSED = "passed"
    FAILED_REOPENED = "failed_reopened"
    UNVERIFIABLE = "unverifiable"
    ERROR = "error"


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    action: VerifyAction
    error: str = ""
    model: str | None = None
    usage: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""


def _from_run(ok: bool, action: VerifyAction, run: RunResult, error: str = "") -> VerifyResult:
    return VerifyResult(ok, action, error or run.error, run.model, run.usage, run.output)


class ManualStepVerifier:

    def __init__(self, gh: ManualStepGitHub, runner: AgentRunner, trust: Trust) -> None:
        self._gh, self._runner, self._trust = gh, runner, trust

    def verify(self, issue: ClosedManualStepIssue, cwd: str) -> VerifyResult:
        with tempfile.TemporaryDirectory(prefix="manual-step-verdict-") as tmp:
            verdict_path = Path(tmp) / "verdict.json"
            prompt = manual_step_verifier_prompt(issue, self._trust, verdict_path)
            run_res = self._runner.run(prompt, cwd)
            return self._finalize(issue, run_res, verdict_path)

    def _post_error(self, issue: ClosedManualStepIssue, reason: str, run_res: RunResult) -> VerifyResult:
        body = format_verification_error_comment(issue.thread.number, issue.closed_at, reason)
        self._gh.comment_issue(issue.thread.number, body)
        return _from_run(False, VerifyAction.ERROR, run_res, reason)

    def _finalize(self, issue: ClosedManualStepIssue, run_res: RunResult, verdict_path: Path) -> VerifyResult:
        if not run_res.ok:
            reason = f"verifier agent failed: {run_res.error or 'unknown error'}"
            return self._post_error(issue, reason, run_res)
        try:
            verdict = parse_verification_verdict(verdict_path)
        except ValueError as exc:
            return self._post_error(issue, f"invalid verification verdict: {exc}", run_res)
        return self._apply_verdict(issue, verdict, run_res)

    def _apply_verdict(
        self, issue: ClosedManualStepIssue, verdict: VerificationVerdict, run_res: RunResult
    ) -> VerifyResult:
        num = issue.thread.number
        if verdict.verdict is ManualStepVerdict.FAILED:
            self._gh.reopen_issue(num)
            body = format_verification_comment(num, issue.closed_at, verdict, reopened=True)
            self._gh.comment_issue(num, body)
            return _from_run(True, VerifyAction.FAILED_REOPENED, run_res)
        body = format_verification_comment(num, issue.closed_at, verdict, reopened=False)
        self._gh.comment_issue(num, body)
        action = (
            VerifyAction.PASSED
            if verdict.verdict is ManualStepVerdict.PASSED
            else VerifyAction.UNVERIFIABLE
        )
        return _from_run(True, action, run_res)
