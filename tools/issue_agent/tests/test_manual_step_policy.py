from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from issue_agent.manual_step_policy import (
    MANUAL_STEP_LABEL,
    MANUAL_STEP_MARKER,
    VERIFY_MARKER_PREFIX,
    CheckOutcome,
    ClosedManualStepIssue,
    ManualStepEligibility,
    ManualStepVerdict,
    VerificationCheck,
    VerificationVerdict,
    classify_closed_manual_step,
    format_manual_step_issue_body,
    format_verification_comment,
    format_verification_error_comment,
    has_source_ref,
    is_manual_step_issue,
    latest_verification_closed_at,
    parse_verification_verdict,
)
from issue_agent.thread import MARKER, Entry, Kind, Thread, Trust

OWNER = "wlindley"
BOT = "forecast-agent[bot]"
TRUST = Trust(OWNER, {BOT})


def _dt(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 14, hour, minute, tzinfo=timezone.utc)


def _issue(
    body: str = f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps",
    *,
    author: str = BOT,
    labels: frozenset[str] = frozenset({MANUAL_STEP_LABEL}),
    closed_at: datetime | None = None,
    closed_by: str | None = OWNER,
    state_reason: str | None = "COMPLETED",
    extra: tuple[Entry, ...] = (),
) -> ClosedManualStepIssue:
    entries = (Entry(author, body, _dt(1)), *extra)
    thread = Thread(Kind.ISSUE, 175, "Manual step", "https://example.test/175", entries)
    return ClosedManualStepIssue(
        thread=thread,
        labels=labels,
        closed_at=closed_at or _dt(2),
        closed_by=closed_by,
        state_reason=state_reason,
    )


class ManualStepDetectionTest(unittest.TestCase):
    def test_detects_by_label_marker_both_and_rejects_neither(self) -> None:
        self.assertTrue(is_manual_step_issue("plain body", [MANUAL_STEP_LABEL]))
        self.assertTrue(is_manual_step_issue("plain body", ["Manual-Step"]))
        self.assertTrue(is_manual_step_issue(f"intro\n{MANUAL_STEP_MARKER}\nbody", []))
        self.assertTrue(is_manual_step_issue(MANUAL_STEP_MARKER, [MANUAL_STEP_LABEL]))
        self.assertFalse(is_manual_step_issue("normal issue", ["bug", "enhancement"]))

    def test_has_source_ref_matches_exact_line_without_prefix_collision(self) -> None:
        body = f"{MANUAL_STEP_MARKER}\n\nTriggered by: #42\n\n## Steps"
        self.assertTrue(has_source_ref(body, "#42"))
        self.assertFalse(has_source_ref(body, "#4"))
        self.assertFalse(has_source_ref("Triggered by: #420", "#42"))


class ManualStepEligibilityTest(unittest.TestCase):
    def test_accepts_trusted_owner_or_marked_bot_closed_by_owner(self) -> None:
        self.assertEqual(classify_closed_manual_step(_issue(author=BOT), TRUST), ManualStepEligibility.ELIGIBLE)
        owner_issue = _issue(body="run cmd", author=OWNER, labels=frozenset({MANUAL_STEP_LABEL}))
        self.assertEqual(classify_closed_manual_step(owner_issue, TRUST), ManualStepEligibility.ELIGIBLE)

    def test_rejects_non_manual_step_issue(self) -> None:
        plain = _issue(body="regular issue", author=OWNER, labels=frozenset())
        self.assertEqual(classify_closed_manual_step(plain, TRUST), ManualStepEligibility.NOT_MANUAL_STEP)

    def test_rejects_untrusted_author_unmarked_bot_and_non_owner_closer(self) -> None:
        self.assertEqual(classify_closed_manual_step(_issue(author="mallory"), TRUST), ManualStepEligibility.UNTRUSTED)
        unmarked_bot = _issue(body=f"{MANUAL_STEP_MARKER}\nno bot marker", author=BOT)
        self.assertEqual(classify_closed_manual_step(unmarked_bot, TRUST), ManualStepEligibility.UNTRUSTED)
        self.assertEqual(classify_closed_manual_step(_issue(closed_by="mallory"), TRUST), ManualStepEligibility.UNTRUSTED)
        self.assertEqual(classify_closed_manual_step(_issue(closed_by=None), TRUST), ManualStepEligibility.UNTRUSTED)

    def test_rejects_not_planned_and_already_verified_but_accepts_newer_reclose(self) -> None:
        self.assertEqual(
            classify_closed_manual_step(_issue(state_reason="NOT_PLANNED"), TRUST),
            ManualStepEligibility.NOT_PLANNED,
        )
        verify_at_2 = Entry(
            BOT,
            f"{MARKER}\n{VERIFY_MARKER_PREFIX} closed_at=2026-12-14T02:00:00Z verdict=passed -->\nok",
            _dt(2, 1),
        )
        untrusted_verify = Entry(
            "mallory",
            f"{MARKER}\n{VERIFY_MARKER_PREFIX} closed_at=2026-12-14T09:00:00Z verdict=passed -->\nspoof",
            _dt(2, 2),
        )
        same_close = _issue(closed_at=_dt(2), extra=(verify_at_2, untrusted_verify))
        self.assertEqual(latest_verification_closed_at(same_close.thread, TRUST), _dt(2))
        self.assertEqual(classify_closed_manual_step(same_close, TRUST), ManualStepEligibility.ALREADY_VERIFIED)
        reclosed = _issue(closed_at=_dt(3), extra=(verify_at_2, untrusted_verify))
        self.assertEqual(classify_closed_manual_step(reclosed, TRUST), ManualStepEligibility.ELIGIBLE)

    def test_closed_manual_step_issue_rejects_pr_thread_and_naive_datetime(self) -> None:
        pr_thread = Thread(Kind.PULL_REQUEST, 9, "PR", "https://example.test/pr/9", ())
        with self.assertRaises(ValueError):
            ClosedManualStepIssue(pr_thread, frozenset({MANUAL_STEP_LABEL}), _dt(2), OWNER)
        issue_thread = Thread(Kind.ISSUE, 9, "I", "https://example.test/9", ())
        with self.assertRaises(ValueError):
            ClosedManualStepIssue(issue_thread, frozenset({MANUAL_STEP_LABEL}), datetime(2026, 1, 1), OWNER)


class VerificationVerdictAndFormatTest(unittest.TestCase):
    def test_parses_valid_verdicts_and_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "verdict.json"
            payload = {
                "verdict": "passed",
                "summary": "All checks passed.",
                "checks": [
                    {"name": "workflow trigger", "status": "passed", "detail": "closed present"},
                    {"name": "private secret", "status": "skipped", "detail": "not visible"},
                ],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            parsed = parse_verification_verdict(path)
            self.assertEqual(parsed.verdict, ManualStepVerdict.PASSED)
            self.assertEqual(parsed.summary, "All checks passed.")
            self.assertEqual(
                parsed.checks,
                (
                    VerificationCheck("workflow trigger", CheckOutcome.PASSED, "closed present"),
                    VerificationCheck("private secret", CheckOutcome.SKIPPED, "not visible"),
                ),
            )

    def test_rejects_missing_malformed_or_invalid_verdict_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            with self.assertRaises(ValueError):
                parse_verification_verdict(missing)
            path = Path(td) / "verdict.json"
            bad_payloads = [
                "{not-json",
                "[]",
                json.dumps({"verdict": "unknown", "summary": "ok"}),
                json.dumps({"verdict": "passed", "summary": "   "}),
                json.dumps({"verdict": "failed", "summary": "bad", "checks": "not-a-list"}),
                json.dumps({"verdict": "failed", "summary": "bad", "checks": [{"name": "c", "status": "nope", "detail": "d"}]}),
            ]
            for raw in bad_payloads:
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_verification_verdict(path)

    def test_formats_verification_comments_and_manual_step_issue_body(self) -> None:
        failed = VerificationVerdict(
            ManualStepVerdict.FAILED,
            "Workflow trigger missing.",
            (VerificationCheck("issue-agent.yml", CheckOutcome.FAILED, "closed not listed"),),
        )
        failed_md = format_verification_comment(175, _dt(2), failed, reopened=True)
        self.assertIn(MARKER, failed_md)
        self.assertIn(f"{VERIFY_MARKER_PREFIX} closed_at=2026-12-14T02:00:00Z verdict=failed -->", failed_md)
        self.assertIn("`issue-agent.yml`", failed_md)
        self.assertIn("reopened", failed_md.lower())

        unverifiable = VerificationVerdict(ManualStepVerdict.UNVERIFIABLE, "Private console change.")
        unv_md = format_verification_comment(175, _dt(2), unverifiable, reopened=False)
        self.assertIn("verdict=unverifiable -->", unv_md)
        self.assertIn("least-privilege", unv_md)

        err_md = format_verification_error_comment(175, _dt(2), "runner timeout")
        self.assertIn(f"{VERIFY_MARKER_PREFIX} closed_at=2026-12-14T02:00:00Z verdict=error -->", err_md)
        self.assertIn("runner timeout", err_md)

        body = format_manual_step_issue_body("Update workflow", "```bash\ngit pull\n```", "- Check file", source_ref="#173")
        self.assertIn(MARKER, body)
        self.assertIn(MANUAL_STEP_MARKER, body)
        self.assertIn("Triggered by: #173", body)
        self.assertIn("## Steps", body)
        self.assertIn("## Verification", body)


if __name__ == "__main__":
    unittest.main()
