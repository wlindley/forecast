from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from forecast_common.clock import format_iso_utc
from issue_agent.manual_step_policy import ClosedManualStepIssue
from issue_agent.shepherd_policy import PullRequestState
from issue_agent.thread import Entry, Thread, Trust

TEMPLATE_PATH = Path(__file__).with_name("worker_prompt.md")
SHEPHERD_TEMPLATE_PATH = Path(__file__).with_name("shepherd_prompt.md")
VERIFIER_TEMPLATE_PATH = Path(__file__).with_name("verifier_prompt.md")
_SHEPHERD_SPLIT = "<!-- template:ci-fix -->"
_PLACEHOLDER = re.compile(r"\{(kind|number|title|url|owner|transcript|manual_step_guidance)\}")
_SHEPHERD_PLACEHOLDER = re.compile(
    r"\{(number|title|head_ref|base_ref|url|owner|transcript|conflicted_paths|failure_log|verdict_path)\}"
)
_VERIFIER_PLACEHOLDER = re.compile(
    r"\{(number|title|url|owner|closed_at|transcript|verdict_path)\}"
)


def _format_entry(entry: Entry) -> str:
    when = entry.created_at.isoformat()
    where = f" — `{entry.location.display}`" if entry.location is not None else ""
    return f"### {entry.author} ({when}){where}\n{entry.body}"


def _transcript(thread: Thread, trust: Trust) -> str:
    entries = thread.trusted_entries(trust)
    return "\n\n".join(_format_entry(e) for e in entries) or "(no trusted entries)"


def _manual_step_guidance(owner: str) -> str:
    return (
        "\n## Manual-step issue\n"
        f"- This is an open `manual-step` issue where `{owner}` is asking for help, "
        "clarification, or troubleshooting on the manual steps above.\n"
        f"- Answer `{owner}`'s question, troubleshoot errors, or provide updated "
        "copy-paste commands in **one** marked comment on this issue.\n"
        "- Do **not** open a duplicate `manual-step` issue for this thread.\n"
        f"- Do **not** close this issue (`{owner}` closes it when ready to trigger "
        "automated verification).\n"
        f"- Do **not** open a PR unless `{owner}` explicitly asks for a repository "
        "code change.\n"
    )


def worker_prompt(thread: Thread, trust: Trust, template: str | None = None) -> str:
    body = TEMPLATE_PATH.read_text() if template is None else template
    values = {
        "kind": thread.kind.value,
        "number": str(thread.number),
        "title": thread.title,
        "url": thread.url,
        "owner": trust.owner,
        "transcript": _transcript(thread, trust),
        "manual_step_guidance": _manual_step_guidance(trust.owner) if thread.manual_step else "",
    }
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], body)


def _shepherd_templates(raw: str | None) -> tuple[str, str]:
    text = SHEPHERD_TEMPLATE_PATH.read_text(encoding="utf-8") if raw is None else raw
    conflict_tpl, sep, ci_tpl = text.partition(_SHEPHERD_SPLIT)
    if not sep:
        raise ValueError(f"shepherd template missing separator {_SHEPHERD_SPLIT!r}")
    return conflict_tpl.strip() + "\n", ci_tpl.strip() + "\n"


def _shepherd_values(pr: PullRequestState, trust: Trust, verdict_path: str | Path) -> dict[str, str]:
    return {
        "number": str(pr.thread.number),
        "title": pr.thread.title,
        "head_ref": pr.head_ref,
        "base_ref": pr.base_ref,
        "url": pr.thread.url,
        "owner": trust.owner,
        "transcript": _transcript(pr.thread, trust),
        "verdict_path": str(verdict_path),
    }


def _render_shepherd(template: str, values: Mapping[str, str]) -> str:
    return _SHEPHERD_PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def shepherd_conflict_prompt(
    pr: PullRequestState,
    trust: Trust,
    conflicted_paths: Sequence[str],
    verdict_path: str | Path,
    template: str | None = None,
) -> str:
    conflict_tpl, _ = _shepherd_templates(template)
    paths_md = "\n".join(f"- `{p}`" for p in conflicted_paths) or "(none listed)"
    values = {**_shepherd_values(pr, trust, verdict_path), "conflicted_paths": paths_md, "failure_log": ""}
    return _render_shepherd(conflict_tpl, values)


def shepherd_ci_fix_prompt(
    pr: PullRequestState,
    trust: Trust,
    failure_log: str,
    verdict_path: str | Path,
    template: str | None = None,
) -> str:
    _, ci_tpl = _shepherd_templates(template)
    log_text = failure_log.strip() or "(no failure log available)"
    values = {**_shepherd_values(pr, trust, verdict_path), "conflicted_paths": "", "failure_log": log_text}
    return _render_shepherd(ci_tpl, values)


def manual_step_verifier_prompt(
    issue: ClosedManualStepIssue,
    trust: Trust,
    verdict_path: str | Path,
    template: str | None = None,
) -> str:
    body = VERIFIER_TEMPLATE_PATH.read_text(encoding="utf-8") if template is None else template
    values = {
        "number": str(issue.thread.number),
        "title": issue.thread.title,
        "url": issue.thread.url,
        "owner": trust.owner,
        "closed_at": format_iso_utc(issue.closed_at),
        "transcript": _transcript(issue.thread, trust),
        "verdict_path": str(verdict_path),
    }
    return _VERIFIER_PLACEHOLDER.sub(lambda m: values[m.group(1)], body)
