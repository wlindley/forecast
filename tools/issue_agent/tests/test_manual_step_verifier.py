from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from issue_agent.boundaries import RunResult
from issue_agent.manual_step_policy import (
    MANUAL_STEP_LABEL,
    MANUAL_STEP_MARKER,
    VERIFY_MARKER_PREFIX,
    ClosedManualStepIssue,
)
from issue_agent.manual_step_verifier import ManualStepVerifier, VerifyAction
from issue_agent.tests.fakes import FakeManualStepGitHub, VerdictFakeRunner
from issue_agent.thread import MARKER, Entry, Kind, Thread, Trust

OWNER = "wlindley"
BOT = "forecast-agent[bot]"
TRUST = Trust(OWNER, {BOT})


def _make_closed_issue(number: int = 175) -> ClosedManualStepIssue:
    t0 = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 12, 14, 2, 0, tzinfo=timezone.utc)
    thread = Thread(
        Kind.ISSUE,
        number,
        "Add closed trigger",
        f"https://example.test/{number}",
        (Entry(BOT, f"{MARKER}\n{MANUAL_STEP_MARKER}\nUpdate workflow", t0),),
    )
    return ClosedManualStepIssue(thread, frozenset({MANUAL_STEP_LABEL}), t1, OWNER, "COMPLETED")


class ManualStepVerifierTest(unittest.TestCase):
    def test_passed_verdict_comments_without_reopening(self) -> None:
        gh = FakeManualStepGitHub()
        payload = json.dumps({
            "verdict": "passed",
            "summary": "Trigger added on main.",
            "checks": [{"name": "issue-agent.yml", "status": "passed", "detail": "closed listed"}],
        })
        runner = VerdictFakeRunner(RunResult(True, model="sonnet", usage={"total_tokens": 50}), payload)
        res = ManualStepVerifier(gh, runner, TRUST).verify(_make_closed_issue(), "/work")
        self.assertEqual((res.ok, res.action, res.model), (True, VerifyAction.PASSED, "sonnet"))
        self.assertEqual(gh.reopened, [])
        self.assertEqual(len(gh.comments), 1)
        self.assertIn("verdict=passed -->", gh.comments[0][1])

    def test_failed_verdict_reopens_before_commenting_and_aborts_if_reopen_raises(self) -> None:
        gh = FakeManualStepGitHub()
        payload = json.dumps({
            "verdict": "failed",
            "summary": "Trigger still missing.",
            "checks": [{"name": "issue-agent.yml", "status": "failed", "detail": "closed absent"}],
        })
        runner = VerdictFakeRunner(RunResult(True, model="opus"), payload)
        res = ManualStepVerifier(gh, runner, TRUST).verify(_make_closed_issue(), "/work")
        self.assertEqual((res.ok, res.action), (True, VerifyAction.FAILED_REOPENED))
        self.assertEqual(gh.events, ["reopen:175", "comment:175"])
        self.assertIn("verdict=failed -->", gh.comments[0][1])

        failing_gh = FakeManualStepGitHub(fail_reopen=True)
        with self.assertRaises(RuntimeError):
            ManualStepVerifier(failing_gh, runner, TRUST).verify(_make_closed_issue(), "/work")
        self.assertEqual(failing_gh.comments, [])

    def test_unverifiable_verdict_comments_and_leaves_closed(self) -> None:
        gh = FakeManualStepGitHub()
        payload = json.dumps({"verdict": "unverifiable", "summary": "Console-only setting.", "checks": []})
        runner = VerdictFakeRunner(RunResult(True, model="sonnet"), payload)
        res = ManualStepVerifier(gh, runner, TRUST).verify(_make_closed_issue(), "/work")
        self.assertEqual((res.ok, res.action), (True, VerifyAction.UNVERIFIABLE))
        self.assertEqual(gh.reopened, [])
        self.assertIn("verdict=unverifiable -->", gh.comments[0][1])

    def test_runner_failure_or_bad_verdict_posts_error_comment_without_reopening(self) -> None:
        gh1 = FakeManualStepGitHub()
        res1 = ManualStepVerifier(gh1, VerdictFakeRunner(RunResult(False, "timeout")), TRUST).verify(
            _make_closed_issue(), "/work"
        )
        self.assertEqual((res1.ok, res1.action), (False, VerifyAction.ERROR))
        self.assertEqual(gh1.reopened, [])
        self.assertIn(f"{VERIFY_MARKER_PREFIX} closed_at=2026-12-14T02:00:00Z verdict=error -->", gh1.comments[0][1])

        gh2 = FakeManualStepGitHub()
        res2 = ManualStepVerifier(gh2, VerdictFakeRunner(RunResult(True), "{bad json"), TRUST).verify(
            _make_closed_issue(), "/work"
        )
        self.assertEqual((res2.ok, res2.action), (False, VerifyAction.ERROR))
        self.assertEqual(gh2.reopened, [])
        self.assertIn("verdict=error -->", gh2.comments[0][1])


if __name__ == "__main__":
    unittest.main()
