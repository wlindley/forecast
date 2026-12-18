from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.manual_step_policy import format_manual_step_issue_body
from issue_agent.post_merge_runbook import (
    SETUP_VM_SUBSUMED,
    ManualStepAction,
    match_manual_step_action,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_POST_MERGE_TITLE_RE = re.compile(r"^(?:post[- ]merge|manual)\b.*\bsteps?\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_EXEMPTION_RE = re.compile(r"<!--\s*manual-step:\s*none(?:\s*[:—-]\s*|\s+)(.+?)\s*-->", re.IGNORECASE)
_CLOSING_REF_RE = re.compile(r"\b(?:closes?|fix(?:es|ed)?|resolves?|triggered\s+by)\b[^#\n]{0,20}#(\d+)\b", re.IGNORECASE)
_NUM_REF_RE = re.compile(r"#(\d+)\b")
_TRIGGERED_BY_LINE_RE = re.compile(r"^\s*Triggered by:\s*(.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class MergedPullRequest:
    number: int
    title: str
    body: str
    changed_files: tuple[str, ...]

    def __post_init__(self) -> None:
        require_pos_int(self.number, "pr number")
        require_non_empty_str(self.title, "pr title")


@dataclass(frozen=True)
class ManualStepIssueRef:
    number: int
    body: str
    state: str


@dataclass(frozen=True)
class PostMergePlan:
    should_create: bool
    title: str = ""
    body: str = ""
    matched_issue: int | None = None
    exemption_reason: str | None = None
    actions: tuple[ManualStepAction, ...] = ()


def extract_manual_step_exemption(pr_body: str) -> str | None:
    match = _EXEMPTION_RE.search(pr_body or "")
    if match is None:
        return None
    reason = match.group(1).strip()
    return reason if reason else None


def extract_post_merge_sections(pr_body: str) -> tuple[tuple[str, str], ...]:
    sections: list[tuple[str, str]] = []
    in_fence = False
    active_level: int | None = None
    active_title = ""
    buf: list[str] = []
    for line in (pr_body or "").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            if active_level is not None:
                buf.append(line)
            continue
        heading = None if in_fence else _HEADING_RE.match(line.strip())
        if heading is not None:
            level, title = len(heading.group(1)), heading.group(2).strip()
            if active_level is not None and level <= active_level:
                sections.append((active_title, "\n".join(buf).strip()))
                active_level, active_title, buf = None, "", []
            if active_level is None and _POST_MERGE_TITLE_RE.match(title):
                active_level, active_title, buf = level, title, []
                continue
        if active_level is not None:
            buf.append(line)
    if active_level is not None:
        sections.append((active_title, "\n".join(buf).strip()))
    return tuple(sections)


def extract_referenced_issue_numbers(pr_body: str) -> frozenset[int]:
    refs: set[int] = set()
    for match in _CLOSING_REF_RE.finditer(pr_body or ""):
        refs.add(int(match.group(1)))
    for line in (pr_body or "").splitlines():
        lowered = line.lower()
        if "manual-step" in lowered or "manual step" in lowered:
            for match in _NUM_REF_RE.finditer(line):
                refs.add(int(match.group(1)))
    return frozenset(refs)


def _issue_triggered_numbers(issue_body: str) -> frozenset[int]:
    refs: set[int] = set()
    for line in (issue_body or "").splitlines():
        match = _TRIGGERED_BY_LINE_RE.match(line)
        if match is not None:
            for num in _NUM_REF_RE.finditer(match.group(1)):
                refs.add(int(num.group(1)))
    return frozenset(refs)


def collect_post_merge_actions(changed_files: Sequence[str], pr_body: str) -> tuple[ManualStepAction, ...]:
    by_key: dict[str, ManualStepAction] = {}
    for path in sorted(set(changed_files)):
        action = match_manual_step_action(path)
        if action is not None and action.key not in by_key:
            by_key[action.key] = action
    if "setup-vm" in by_key:
        for key in SETUP_VM_SUBSUMED:
            by_key.pop(key, None)
    actions = list(by_key.values())
    for idx, (title, content) in enumerate(extract_post_merge_sections(pr_body), start=1):
        steps = f"**{title} (from PR description):**\n{content}" if content else f"**{title}** (see PR description)."
        actions.append(
            ManualStepAction(
                key=f"pr-body-{idx}",
                summary=f"complete `{title}`",
                steps_md=steps,
                verification_md=f"Confirm the steps in `{title}` completed without errors.",
            )
        )
    return tuple(actions)


def _find_existing_issue(pr: MergedPullRequest, issues: Sequence[ManualStepIssueRef]) -> int | None:
    linked = extract_referenced_issue_numbers(pr.body)
    matches = sorted(
        issue.number
        for issue in issues
        if issue.number in linked
        or pr.number in _issue_triggered_numbers(issue.body)
        or bool(_issue_triggered_numbers(issue.body) & linked)
    )
    return matches[0] if matches else None


def plan_post_merge_manual_step(
    pr: MergedPullRequest,
    existing_issues: Sequence[ManualStepIssueRef],
) -> PostMergePlan:
    actions = collect_post_merge_actions(pr.changed_files, pr.body)
    if not actions:
        return PostMergePlan(False)
    exemption = extract_manual_step_exemption(pr.body)
    if exemption is not None:
        return PostMergePlan(False, exemption_reason=exemption, actions=actions)
    matched = _find_existing_issue(pr, existing_issues)
    if matched is not None:
        return PostMergePlan(False, matched_issue=matched, actions=actions)
    summary = f"post-merge steps for #{pr.number} ({', '.join(a.summary for a in actions)})"
    steps_md = "\n\n".join(f"{i}. {a.steps_md}" for i, a in enumerate(actions, start=1))
    verify_md = "\n".join(f"- {a.verification_md}" for a in actions)
    body = format_manual_step_issue_body(summary, steps_md, verify_md, source_ref=f"#{pr.number}")
    title = f"Manual steps: {pr.title} (#{pr.number})"
    return PostMergePlan(True, title=title, body=body, actions=actions)
