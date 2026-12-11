"""Pure domain policy for PR shepherding: eligibility, markers, and escalation text.

User docs:
    Build `PullRequestState` and `ReviewDecision` values, call
    `classify_pr(pr, trust)` to decide whether a PR is `ELIGIBLE` for
    shepherding, `DEFER_TO_WORKER`, `NOT_APPROVED`, `PAUSED_FOR_REREVIEW`, or
    `INELIGIBLE`, and format re-review comments with
    `format_escalation_comment(...)`.

Maintainer docs:
    Depends only on `issue_agent.thread` and `forecast_common` (zero I/O).
    Eligibility enforces owner-only approval via REST `ReviewDecision` state,
    unanswered owner comment precedence (`DEFER_TO_WORKER`), and escalation
    pausing keyed off trusted marked comments carrying
    `ESCALATION_MARKER_PREFIX` so unmarked bot/third-party noise cannot pause
    or approve a PR.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from forecast_common.clock import require_utc
from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.thread import MARKER, Kind, Thread, Trust

ESCALATION_MARKER_PREFIX = "<!-- forecast-agent-shepherd:re-review"
REQUIRED_CHECK_NAME = "unit-tests"
GITHUB_ACTIONS_APP_ID = 15368


class CheckStatus(Enum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


class ReviewState(Enum):
    APPROVED = "APPROVED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"
    DISMISSED = "DISMISSED"


class Eligibility(Enum):
    ELIGIBLE = "eligible"
    DEFER_TO_WORKER = "defer_to_worker"
    NOT_APPROVED = "not_approved"
    PAUSED_FOR_REREVIEW = "paused_for_rereview"
    INELIGIBLE = "ineligible"


@dataclass(frozen=True)
class ReviewDecision:
    author: str
    state: ReviewState
    submitted_at: datetime
    review_id: int

    def __post_init__(self) -> None:
        require_non_empty_str(self.author, "review author")
        require_utc(self.submitted_at, "review submitted_at")
        require_pos_int(self.review_id, "review_id")


@dataclass(frozen=True)
class PullRequestState:
    thread: Thread
    head_ref: str
    head_oid: str
    base_ref: str
    is_draft: bool
    is_cross_repo: bool
    auto_merge_enabled: bool
    reviews: tuple[ReviewDecision, ...]
    check_status: CheckStatus
    failed_check_run_id: int | None = None

    def __post_init__(self) -> None:
        if self.thread.kind is not Kind.PULL_REQUEST:
            raise ValueError("PullRequestState requires a PULL_REQUEST thread")
        require_non_empty_str(self.head_ref, "head_ref")
        require_non_empty_str(self.head_oid, "head_oid")
        require_non_empty_str(self.base_ref, "base_ref")
        if self.failed_check_run_id is not None:
            require_pos_int(self.failed_check_run_id, "failed_check_run_id")


def latest_owner_approval(pr: PullRequestState, owner: str) -> ReviewDecision | None:
    """Return the owner's latest state-changing review iff it is APPROVED."""
    owner_reviews = [r for r in pr.reviews if r.author == owner]
    if not owner_reviews:
        return None
    latest = max(owner_reviews, key=lambda r: (r.submitted_at, r.review_id))
    return latest if latest.state is ReviewState.APPROVED else None


def latest_escalation_at(thread: Thread, trust: Trust) -> datetime | None:
    """Return the timestamp of the newest trusted shepherd re-review comment."""
    stamps = [
        e.created_at
        for e in thread.trusted_entries(trust)
        if e.is_agent_reply(trust.marker) and ESCALATION_MARKER_PREFIX in e.body
    ]
    return max(stamps) if stamps else None


def classify_pr(pr: PullRequestState, trust: Trust) -> Eligibility:
    """Classify whether `pr` is eligible for automated shepherding."""
    if pr.is_draft or pr.is_cross_repo or pr.base_ref != "main":
        return Eligibility.INELIGIBLE
    if pr.thread.needs_response(trust):
        return Eligibility.DEFER_TO_WORKER
    approval = latest_owner_approval(pr, trust.owner)
    if approval is None:
        return Eligibility.NOT_APPROVED
    escalated_at = latest_escalation_at(pr.thread, trust)
    if escalated_at is not None and approval.submitted_at <= escalated_at:
        return Eligibility.PAUSED_FOR_REREVIEW
    return Eligibility.ELIGIBLE


def is_workflow_path(path: str) -> bool:
    """Return True if `path` touches `.github/workflows/`."""
    norm = path.lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm == ".github/workflows" or norm.startswith(".github/workflows/")


def format_escalation_comment(
    pr_number: int,
    head_oid: str,
    title: str,
    reasons: Sequence[str],
    summary: str,
    changed_files: Sequence[str],
) -> str:
    """Build a marked shepherd comment pausing automation until re-approval."""
    require_pos_int(pr_number, "pr_number")
    require_non_empty_str(head_oid, "head_oid")
    require_non_empty_str(title, "title")
    blocks = [
        f"🤖 **Agent:** Needs re-review on PR #{pr_number}: {title}\n"
        f"{MARKER}\n{ESCALATION_MARKER_PREFIX} head={head_oid} -->"
    ]
    if summary.strip():
        blocks.append(f"**Summary:** {summary.strip()}")
    if reasons:
        bullets = "\n".join(f"- {r}" for r in reasons)
        blocks.append(f"**Why re-review is needed:**\n{bullets}")
    if changed_files:
        blocks.append("**Changed files:** " + ", ".join(f"`{p}`" for p in changed_files))
    blocks.append(
        "Auto-merge has been disabled. Please review the update and submit a new "
        "**Approve** review when ready to land."
    )
    return "\n\n".join(blocks)
