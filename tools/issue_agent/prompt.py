"""Build worker and offline shepherd prompts for GitHub threads and PRs.

User docs:
    text = worker_prompt(thread, trust)
    text = shepherd_conflict_prompt(pr, trust, conflicted_paths, verdict_path)
    text = shepherd_ci_fix_prompt(pr, trust, failure_log, verdict_path)

Maintainer docs:
    All prompts embed a pre-filtered transcript of `thread.trusted_entries(trust)`
    only (design §5.4), so untrusted third-party comments never reach the model
    through the harness. Templates live in `worker_prompt.md` and
    `shepherd_prompt.md` beside this module so the self-hosted runner doesn't
    depend on a user's `~/GEMINI.md`. `format_map` is avoided on user-supplied
    text by substituting placeholders in a single pass over the template,
    preventing `{...}` in issue bodies, titles, file paths, or failure logs from
    being interpreted as format specifiers. Inline PR review comments include
    their `CodeLocation.display` on the entry heading so the worker sees which
    file and lines each comment refers to.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from issue_agent.shepherd_policy import PullRequestState
from issue_agent.thread import Entry, Thread, Trust

TEMPLATE_PATH = Path(__file__).with_name("worker_prompt.md")
SHEPHERD_TEMPLATE_PATH = Path(__file__).with_name("shepherd_prompt.md")
_SHEPHERD_SPLIT = "<!-- template:ci-fix -->"
_PLACEHOLDER = re.compile(r"\{(kind|number|title|url|owner|transcript)\}")
_SHEPHERD_PLACEHOLDER = re.compile(
    r"\{(number|title|head_ref|base_ref|url|owner|transcript|conflicted_paths|failure_log|verdict_path)\}"
)


def _format_entry(entry: Entry) -> str:
    when = entry.created_at.isoformat()
    where = f" — `{entry.location.display}`" if entry.location is not None else ""
    return f"### {entry.author} ({when}){where}\n{entry.body}"


def _transcript(thread: Thread, trust: Trust) -> str:
    entries = thread.trusted_entries(trust)
    return "\n\n".join(_format_entry(e) for e in entries) or "(no trusted entries)"


def worker_prompt(thread: Thread, trust: Trust, template: str | None = None) -> str:
    body = TEMPLATE_PATH.read_text() if template is None else template
    values = {
        "kind": thread.kind.value,
        "number": str(thread.number),
        "title": thread.title,
        "url": thread.url,
        "owner": trust.owner,
        "transcript": _transcript(thread, trust),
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
    """Render the offline shepherd prompt for resolving merge conflicts."""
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
    """Render the offline shepherd prompt for fixing a failing `unit-tests` run."""
    _, ci_tpl = _shepherd_templates(template)
    log_text = failure_log.strip() or "(no failure log available)"
    values = {**_shepherd_values(pr, trust, verdict_path), "conflicted_paths": "", "failure_log": log_text}
    return _render_shepherd(ci_tpl, values)
