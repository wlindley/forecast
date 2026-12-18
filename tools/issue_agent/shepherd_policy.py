from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from forecast_common.clock import require_utc
from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.thread import MARKER, Entry, EntryKind, Kind, Thread, Trust

ESCALATION_MARKER_PREFIX = "<!-- forecast-agent-shepherd:re-review"
REQUIRED_CHECK_NAME = "unit-tests"
GITHUB_ACTIONS_APP_ID = 15368
_APPROVAL_COMMENT_RE = re.compile(r"approved[.!]?", re.IGNORECASE)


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
class OwnerApproval:
    approved_at: datetime
    via_comment: bool

    def __post_init__(self) -> None:
        require_utc(self.approved_at, "approval approved_at")
        if not isinstance(self.via_comment, bool):
            raise ValueError("approval via_comment must be a bool")


def _pr_body_entry(thread: Thread) -> Entry | None:
    for entry in thread.entries:
        if entry.kind is EntryKind.ISSUE_BODY:
            return entry
    return thread.entries[0] if thread.entries else None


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

    @property
    def author(self) -> str | None:
        body = _pr_body_entry(self.thread)
        return body.author if body is not None else None


def is_approval_comment(body: str) -> bool:
    return bool(_APPROVAL_COMMENT_RE.fullmatch(body.strip()))


def is_owner_authored(pr: PullRequestState, owner: str) -> bool:
    return pr.author == owner


def _latest_review_decision(reviews: Sequence[ReviewDecision], author: str) -> ReviewDecision | None:
    authored = [r for r in reviews if r.author == author]
    if not authored:
        return None
    return max(authored, key=lambda r: (r.submitted_at, r.review_id))


def has_bot_github_approval(pr: PullRequestState, trust: Trust) -> bool:
    return any(
        (decision := _latest_review_decision(pr.reviews, login)) is not None
        and decision.state is ReviewState.APPROVED
        for login in trust.agent_logins
    )


def _latest_owner_comment_approval(pr: PullRequestState, trust: Trust) -> OwnerApproval | None:
    body_entry = _pr_body_entry(pr.thread)
    owner_entries = [
        e for e in pr.thread.trusted_entries(trust)
        if e is not body_entry and e.kind is not EntryKind.ISSUE_BODY and trust.is_request(e)
    ]
    if not owner_entries:
        return None
    max_ts = owner_entries[-1].created_at
    at_latest = [e for e in owner_entries if e.created_at == max_ts]
    if all(e.kind in (EntryKind.ISSUE_COMMENT, EntryKind.REVIEW) and is_approval_comment(e.body) for e in at_latest):
        return OwnerApproval(max_ts, via_comment=True)
    return None


def latest_owner_approval(pr: PullRequestState, trust: Trust) -> OwnerApproval | None:
    if is_owner_authored(pr, trust.owner):
        return _latest_owner_comment_approval(pr, trust)
    latest = _latest_review_decision(pr.reviews, trust.owner)
    if latest is None or latest.state is not ReviewState.APPROVED:
        return None
    return OwnerApproval(latest.submitted_at, via_comment=False)


def latest_escalation_at(thread: Thread, trust: Trust) -> datetime | None:
    stamps = [
        e.created_at
        for e in thread.trusted_entries(trust)
        if e.is_agent_reply(trust.marker) and ESCALATION_MARKER_PREFIX in e.body
    ]
    return max(stamps) if stamps else None


def classify_pr(pr: PullRequestState, trust: Trust) -> Eligibility:
    if pr.is_draft or pr.is_cross_repo or pr.base_ref != "main":
        return Eligibility.INELIGIBLE
    if (not is_owner_authored(pr, trust.owner) or pr.thread.mention_only) and pr.thread.needs_response(trust):
        return Eligibility.DEFER_TO_WORKER
    approval = latest_owner_approval(pr, trust)
    if approval is None:
        return Eligibility.NOT_APPROVED
    escalated_at = latest_escalation_at(pr.thread, trust)
    if escalated_at is not None and approval.approved_at <= escalated_at:
        return Eligibility.PAUSED_FOR_REREVIEW
    return Eligibility.ELIGIBLE


def is_workflow_path(path: str) -> bool:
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
        "**Approve** review (or comment `approved` on a self-authored PR) when ready to land."
    )
    return "\n\n".join(blocks)


def format_countersign_body(pr_number: int, owner: str) -> str:
    require_pos_int(pr_number, "pr_number")
    require_non_empty_str(owner, "owner")
    return f"🤖 **Agent:** Countersigning PR #{pr_number} per `{owner}` approval comment.\n{MARKER}"
