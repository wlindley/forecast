"""Boundary tests for `issue_agent.shepherd_policy`."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from issue_agent.shepherd_policy import (
    ESCALATION_MARKER_PREFIX,
    CheckStatus,
    Eligibility,
    PullRequestState,
    ReviewDecision,
    ReviewState,
    classify_pr,
    format_escalation_comment,
    is_workflow_path,
    latest_owner_approval,
)
from issue_agent.thread import MARKER, Entry, Kind, Thread, Trust

OWNER = "wlindley"
BOT = "forecast-agent[bot]"
TRUST = Trust(OWNER, {BOT})


def at(minute: int) -> datetime:
    return datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc)


def make_pr(
    entries: tuple[Entry, ...] = (),
    reviews: tuple[ReviewDecision, ...] = (),
    *,
    base_ref: str = "main",
    is_draft: bool = False,
    is_cross_repo: bool = False,
    auto_merge_enabled: bool = False,
    check_status: CheckStatus = CheckStatus.PASSED,
) -> PullRequestState:
    base_entries = entries or (Entry(BOT, f"{MARKER}\nPR body", at(0)),)
    thread = Thread(Kind.PULL_REQUEST, 42, "Ship feature", "https://example.test/pr/42", base_entries)
    return PullRequestState(
        thread=thread,
        head_ref="issue-10-feature",
        head_oid="a" * 40,
        base_ref=base_ref,
        is_draft=is_draft,
        is_cross_repo=is_cross_repo,
        auto_merge_enabled=auto_merge_enabled,
        reviews=reviews,
        check_status=check_status,
    )


class ClassifyPrTest(unittest.TestCase):
    def test_approved_clean_pr_is_eligible(self) -> None:
        pr = make_pr(reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),))
        self.assertEqual(classify_pr(pr, TRUST), Eligibility.ELIGIBLE)

    def test_unapproved_or_revoked_pr_is_not_approved(self) -> None:
        self.assertEqual(classify_pr(make_pr(), TRUST), Eligibility.NOT_APPROVED)
        revoked = make_pr(reviews=(
            ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),
            ReviewDecision(OWNER, ReviewState.CHANGES_REQUESTED, at(6), 2),
        ))
        self.assertEqual(classify_pr(revoked, TRUST), Eligibility.NOT_APPROVED)
        self.assertIsNone(latest_owner_approval(revoked, OWNER))

        reapproved = make_pr(reviews=(
            ReviewDecision(OWNER, ReviewState.CHANGES_REQUESTED, at(5), 1),
            ReviewDecision(OWNER, ReviewState.APPROVED, at(6), 2),
        ))
        self.assertEqual(classify_pr(reapproved, TRUST), Eligibility.ELIGIBLE)

    def test_unanswered_owner_comment_defers_to_worker_until_replied(self) -> None:
        approved = (ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),)
        with_comment = make_pr(
            entries=(
                Entry(BOT, f"{MARKER}\nPR body", at(0)),
                Entry(OWNER, "fix this nit before merging", at(5)),
            ),
            reviews=approved,
        )
        self.assertEqual(classify_pr(with_comment, TRUST), Eligibility.DEFER_TO_WORKER)

        replied = make_pr(
            entries=(
                Entry(BOT, f"{MARKER}\nPR body", at(0)),
                Entry(OWNER, "fix this nit before merging", at(5)),
                Entry(BOT, f"{MARKER}\nfixed!", at(6)),
            ),
            reviews=approved,
        )
        self.assertEqual(classify_pr(replied, TRUST), Eligibility.ELIGIBLE)

    def test_structural_ineligible_cases(self) -> None:
        approved = (ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),)
        self.assertEqual(classify_pr(make_pr(reviews=approved, is_draft=True), TRUST), Eligibility.INELIGIBLE)
        self.assertEqual(classify_pr(make_pr(reviews=approved, is_cross_repo=True), TRUST), Eligibility.INELIGIBLE)
        self.assertEqual(classify_pr(make_pr(reviews=approved, base_ref="dev"), TRUST), Eligibility.INELIGIBLE)

    def test_escalation_pauses_until_newer_owner_approval(self) -> None:
        esc_body = format_escalation_comment(42, "a" * 40, "conflict", ["edited outside hunk"], "Rewrote call", ["a.py"])
        paused = make_pr(
            entries=(Entry(BOT, f"{MARKER}\nPR", at(0)), Entry(BOT, esc_body, at(10))),
            reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),),
        )
        self.assertEqual(classify_pr(paused, TRUST), Eligibility.PAUSED_FOR_REREVIEW)

        same_ts = make_pr(
            entries=(Entry(BOT, f"{MARKER}\nPR", at(0)), Entry(BOT, esc_body, at(10))),
            reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, at(10), 2),),
        )
        self.assertEqual(classify_pr(same_ts, TRUST), Eligibility.PAUSED_FOR_REREVIEW)

        unpaused = make_pr(
            entries=(Entry(BOT, f"{MARKER}\nPR", at(0)), Entry(BOT, esc_body, at(10))),
            reviews=(
                ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),
                ReviewDecision(OWNER, ReviewState.APPROVED, at(11), 2),
            ),
        )
        self.assertEqual(classify_pr(unpaused, TRUST), Eligibility.ELIGIBLE)

    def test_ignores_spoofed_third_party_approvals_and_unmarked_bot_comments(self) -> None:
        spoofed_approval = make_pr(reviews=(ReviewDecision("mallory", ReviewState.APPROVED, at(5), 1),))
        self.assertEqual(classify_pr(spoofed_approval, TRUST), Eligibility.NOT_APPROVED)

        spoofed_pause = make_pr(
            entries=(
                Entry(BOT, f"{MARKER}\nPR", at(0)),
                Entry("mallory", f"{MARKER}\n{ESCALATION_MARKER_PREFIX} head=x -->", at(10)),
                Entry(BOT, f"{ESCALATION_MARKER_PREFIX} head=x -->", at(11)),
            ),
            reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, at(5), 1),),
        )
        self.assertEqual(classify_pr(spoofed_pause, TRUST), Eligibility.ELIGIBLE)


class HelpersAndValidationTest(unittest.TestCase):
    def test_is_workflow_path_and_escalation_formatting(self) -> None:
        self.assertTrue(is_workflow_path(".github/workflows/ci.yml"))
        self.assertTrue(is_workflow_path("./.github/workflows/issue-agent.yml"))
        self.assertFalse(is_workflow_path(".github/CODEOWNERS"))
        self.assertFalse(is_workflow_path("tools/issue_agent/shepherd.py"))

        body = format_escalation_comment(
            42, "deadbeef", "significant conflict", ["conflicting value"], "Chose 60s timeout", ["a.py", "b.py"]
        )
        self.assertTrue(body.startswith("🤖 **Agent:**"))
        self.assertIn(MARKER, body)
        self.assertIn(f"{ESCALATION_MARKER_PREFIX} head=deadbeef -->", body)
        self.assertIn("conflicting value", body)
        self.assertIn("Chose 60s timeout", body)
        self.assertIn("`a.py`, `b.py`", body)

    def test_rejects_invalid_pr_state_and_review_decision(self) -> None:
        issue = Thread(Kind.ISSUE, 1, "t", "u", ())
        with self.assertRaises(ValueError):
            PullRequestState(issue, "b", "abc", "main", False, False, False, (), CheckStatus.PENDING)
        with self.assertRaises(ValueError):
            ReviewDecision(OWNER, ReviewState.APPROVED, datetime(2026, 1, 1, 0, 0), 1)


if __name__ == "__main__":
    unittest.main()
