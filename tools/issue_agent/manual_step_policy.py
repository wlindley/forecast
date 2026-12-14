from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

from forecast_common.clock import parse_iso_utc, require_utc
from forecast_common.validation import require_non_empty_str
from issue_agent.thread import Kind, Thread, Trust

MANUAL_STEP_LABEL = "manual-step"
MANUAL_STEP_MARKER = "<!-- forecast-agent:manual-step -->"
VERIFY_MARKER_PREFIX = "<!-- forecast-agent:manual-step-verify"
_VERIFY_CLOSED_RE = re.compile(r"<!--\s*forecast-agent:manual-step-verify\b[^>]*\bclosed_at=([^\s>]+)")


class ManualStepVerdict(Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNVERIFIABLE = "unverifiable"


class CheckOutcome(Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ManualStepEligibility(Enum):
    ELIGIBLE = "eligible"
    NOT_MANUAL_STEP = "not_manual_step"
    UNTRUSTED = "untrusted"
    NOT_PLANNED = "not_planned"
    ALREADY_VERIFIED = "already_verified"


@dataclass(frozen=True)
class VerificationCheck:
    name: str
    status: CheckOutcome
    detail: str

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "check name")
        require_non_empty_str(self.detail, "check detail")


@dataclass(frozen=True)
class VerificationVerdict:
    verdict: ManualStepVerdict
    summary: str
    checks: tuple[VerificationCheck, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.summary, "verdict summary")


@dataclass(frozen=True)
class ClosedManualStepIssue:
    thread: Thread
    labels: frozenset[str]
    closed_at: datetime
    closed_by: str | None
    state_reason: str | None = None

    def __post_init__(self) -> None:
        if self.thread.kind is not Kind.ISSUE:
            raise ValueError("ClosedManualStepIssue requires an ISSUE thread")
        object.__setattr__(self, "closed_at", require_utc(self.closed_at, "closed_at"))
        object.__setattr__(self, "labels", frozenset(self.labels))


def is_manual_step_issue(body: str, labels: Iterable[str]) -> bool:
    if MANUAL_STEP_MARKER in body:
        return True
    return any(label.strip().lower() == MANUAL_STEP_LABEL for label in labels)


def has_source_ref(body: str, source_ref: str) -> bool:
    target = f"Triggered by: {source_ref.strip()}"
    return any(line.strip() == target for line in body.splitlines())


def latest_verification_closed_at(thread: Thread, trust: Trust) -> datetime | None:
    stamps: list[datetime] = []
    for entry in thread.trusted_entries(trust):
        if not entry.is_agent_reply(trust.marker) or VERIFY_MARKER_PREFIX not in entry.body:
            continue
        for match in _VERIFY_CLOSED_RE.finditer(entry.body):
            try:
                stamps.append(parse_iso_utc(match.group(1), "closed_at"))
            except ValueError:
                continue
    return max(stamps) if stamps else None


def classify_closed_manual_step(issue: ClosedManualStepIssue, trust: Trust) -> ManualStepEligibility:
    body = issue.thread.entries[0].body if issue.thread.entries else ""
    if not is_manual_step_issue(body, issue.labels):
        return ManualStepEligibility.NOT_MANUAL_STEP
    if not issue.thread.entries or not trust.admits(issue.thread.entries[0]):
        return ManualStepEligibility.UNTRUSTED
    if issue.closed_by != trust.owner:
        return ManualStepEligibility.UNTRUSTED
    if (issue.state_reason or "").strip().upper() == "NOT_PLANNED":
        return ManualStepEligibility.NOT_PLANNED
    verified_at = latest_verification_closed_at(issue.thread, trust)
    if verified_at is not None and verified_at >= issue.closed_at:
        return ManualStepEligibility.ALREADY_VERIFIED
    return ManualStepEligibility.ELIGIBLE


def _parse_check(raw: object) -> VerificationCheck:
    if not isinstance(raw, dict):
        raise ValueError("each verification check must be a JSON object")
    status_raw = raw.get("status")
    if status_raw not in ("passed", "failed", "skipped"):
        raise ValueError(f"invalid check status: {status_raw!r}")
    name = require_non_empty_str(raw.get("name"), "check name").strip()
    detail = require_non_empty_str(raw.get("detail"), "check detail").strip()
    return VerificationCheck(name, CheckOutcome(status_raw), detail)


def parse_verification_verdict(verdict_path: Path) -> VerificationVerdict:
    try:
        data = json.loads(verdict_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("verification verdict missing or invalid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("verification verdict must be a JSON object")
    raw_verdict = data.get("verdict")
    if raw_verdict not in ("passed", "failed", "unverifiable"):
        raise ValueError(f"invalid verification verdict: {raw_verdict!r}")
    summary = require_non_empty_str(data.get("summary"), "verdict summary").strip()
    raw_checks = data.get("checks", [])
    if not isinstance(raw_checks, list):
        raise ValueError("verification checks must be a list")
    checks = tuple(_parse_check(item) for item in raw_checks)
    return VerificationVerdict(ManualStepVerdict(raw_verdict), summary, checks)
