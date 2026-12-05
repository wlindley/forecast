"""Build the worker prompt for a single pending GitHub thread.

User docs:
    text = worker_prompt(thread, trust)

Maintainer docs:
    The prompt embeds a pre-filtered transcript of `thread.trusted_entries(trust)`
    only (design §5.4), so untrusted third-party comments never reach the model
    through the harness. The template lives in `worker_prompt.md` beside this
    module so the self-hosted runner doesn't depend on a user's `~/GEMINI.md`.
    `format_map` is avoided on user-supplied text by substituting placeholders
    in a single pass over the template, preventing `{...}` in issue bodies,
    titles, or file paths from being interpreted as format specifiers. Inline
    PR review comments include their `CodeLocation.display` on the entry
    heading so the worker sees which file and lines each comment refers to.
"""
from __future__ import annotations

import re
from pathlib import Path

from issue_agent.thread import Entry, Thread, Trust

TEMPLATE_PATH = Path(__file__).with_name("worker_prompt.md")
_PLACEHOLDER = re.compile(r"\{(kind|number|title|url|owner|transcript)\}")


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
