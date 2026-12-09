"""GitHub adapter + CLI: list threads awaiting an agent response.

User docs:
    python3 -m issue_agent.github_source [--repo OWNER/REPO] [--owner LOGIN]
        [--agent-login BOT_LOGIN ...]
    (run with `tools/` on PYTHONPATH). Prints a JSON array of
    {kind, number, title, url} for pending threads; `[]` means nothing to do.
    `--agent-login` (repeatable, e.g. `forecast-agent[bot]`) names the bot
    identities the agent posts as; without it the agent is assumed to post as
    the owner (the legacy harness).

Maintainer docs:
    Only issues *authored by the owner* are fetched. PRs are listed by any
    author, then kept only if the body has MARKER and the author is trusted
    (owner or an agent login), so third-party threads never reach `thread`.
    Comments and reviews come from the REST API, whose bot logins carry the
    `[bot]` suffix that no human login can have; gh's GraphQL JSON drops it on
    comments, which would let a user named like the App pass as the bot.
    Bot authors from `gh ... list` (`app/<slug>`, is_bot) are mapped to the
    same REST form. Each entry records its `EntryKind` (and REST comment id)
    so `acknowledge(thread)` can post idempotent `eyes` reactions to the exact
    issue or comment endpoint; top-level PR reviews have no reactions API and
    are skipped. Inline PR review comments also parse `path` and `line` (falling
    back to `original_line` as outdated) into `CodeLocation` so the worker
    prompt tells the agent where each comment points. All GitHub I/O lives
    here, behind the injectable `run` callable (`make_gh_runner` injects
    per-call env without mutating `os.environ`), keeping `thread` pure.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from typing import Callable, Iterable, Mapping

from forecast_common.clock import parse_iso_utc
from issue_agent.agy_runner import EnvFactory
from issue_agent.thread import (
    MARKER, CodeLocation, Entry, EntryKind, Kind, Thread, Trust, pending,
)

SEEN_REACTION = "eyes"

Runner = Callable[[list[str]], str]


def gh(args: list[str], *, env: Mapping[str, str] | None = None) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, env=env).stdout


def make_gh_runner(
    env_factory: EnvFactory,
    *,
    run: Callable[..., str] = gh,
) -> Runner:
    """Return a `Runner` injecting a fresh environment mapping on every `gh` call."""
    def _run(args: list[str]) -> str:
        return run(args, env=env_factory())
    return _run


def _login(author: dict) -> str:
    """REST-style login: gh list JSON shows Apps as `app/<slug>` with is_bot."""
    login = author.get("login", "")
    return login.removeprefix("app/") + "[bot]" if author.get("is_bot") else login


def _pos_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _location(raw: dict) -> CodeLocation | None:
    path = raw.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    line = _pos_int(raw.get("line"))
    if line is not None:
        start = _pos_int(raw.get("start_line"))
        return CodeLocation(path, line, start if start is not None and start <= line else None)
    # Outdated diff comments have line=None and carry original_line instead.
    orig = _pos_int(raw.get("original_line"))
    if orig is not None:
        start = _pos_int(raw.get("original_start_line"))
        return CodeLocation(path, orig, start if start is not None and start <= orig else None,
                            outdated=True)
    return CodeLocation(path)


def _entry(raw: dict, kind: EntryKind | None = None) -> Entry:
    when = raw.get("createdAt") or raw.get("submitted_at") or raw.get("created_at")
    author = raw.get("author") or raw.get("user") or {}
    needs_id = kind is not None and kind.needs_source_id
    source_id = raw.get("id") if needs_id else None
    if needs_id and source_id is None:
        kind = None
    location = _location(raw) if kind is EntryKind.REVIEW_COMMENT else None
    return Entry(_login(author), raw.get("body") or "",
                 parse_iso_utc(when or "", "createdAt"),
                 kind=kind, source_id=source_id, location=location)


def _reaction_path(repo: str, thread: Thread, entry: Entry) -> str | None:
    if entry.kind is EntryKind.ISSUE_BODY:
        return f"repos/{repo}/issues/{thread.number}/reactions"
    if entry.kind is EntryKind.ISSUE_COMMENT:
        return f"repos/{repo}/issues/comments/{entry.source_id}/reactions"
    if entry.kind is EntryKind.REVIEW_COMMENT:
        return f"repos/{repo}/pulls/comments/{entry.source_id}/reactions"
    return None


class GitHubSource:
    def __init__(self, repo: str, owner: str, run: Runner = gh, *,
                 agent_logins: Iterable[str] = frozenset()):
        self._repo, self._owner, self._run = repo, owner, run
        self._trust = Trust(owner, agent_logins)

    def _list(self, noun: str, fields: str, *filters: str) -> list[dict]:
        out = self._run([noun, "list", "-R", self._repo, "--state", "open", *filters,
                         "--limit", "100", "--json", fields])
        return json.loads(out)

    def _api(self, path: str) -> list[dict]:
        # --slurp wraps each page in an outer array; flatten so nothing past page 1 is lost.
        out = self._run(["api", "--paginate", "--slurp", f"repos/{self._repo}/{path}?per_page=100"])
        return [item for page in json.loads(out) for item in page]

    def _entries(self, path: str, kind: EntryKind) -> list[Entry]:
        return [_entry(item, kind) for item in self._api(path)]

    def _thread(self, kind: Kind, raw: dict, extra: list[Entry]) -> Thread:
        entries = (_entry(raw, EntryKind.ISSUE_BODY), *extra)
        return Thread(kind, raw["number"], raw["title"], raw["url"], entries)

    def issues(self) -> list[Thread]:
        raws = self._list("issue", "number,title,url,author,body,createdAt",
                          "--author", self._owner)
        return [self._thread(Kind.ISSUE, r,
                             self._entries(f"issues/{r['number']}/comments", EntryKind.ISSUE_COMMENT))
                for r in raws]

    def _pr_entries(self, number: int) -> list[Entry]:
        # Drafts (no submitted_at) aren't published; empty-body reviews (bare
        # approvals carrying inline comments) are noise.
        reviews = [_entry(v, EntryKind.REVIEW) for v in self._api(f"pulls/{number}/reviews")
                   if v.get("submitted_at") and v.get("body")]
        return [
            *self._entries(f"issues/{number}/comments", EntryKind.ISSUE_COMMENT),
            *reviews,
            *self._entries(f"pulls/{number}/comments", EntryKind.REVIEW_COMMENT),
        ]

    def _opened_by_agent(self, raw: dict) -> bool:
        # Marked, and by the owner (legacy) or an agent login: admits() checks both.
        return MARKER in (raw.get("body") or "") and self._trust.admits(_entry(raw))

    def pull_requests(self) -> list[Thread]:
        fields = "number,title,url,author,body,createdAt"
        raws = filter(self._opened_by_agent, self._list("pr", fields))
        return [self._thread(Kind.PULL_REQUEST, r, self._pr_entries(r["number"])) for r in raws]

    def pending(self) -> list[Thread]:
        return pending([*self.issues(), *self.pull_requests()], self._trust)

    def acknowledge(self, thread: Thread, reaction: str = SEEN_REACTION) -> None:
        """Add `reaction` to every unanswered owner request on `thread`."""
        for entry in thread.unanswered_requests(self._trust):
            path = _reaction_path(self._repo, thread, entry)
            if path is not None:
                self._run(["api", "--method", "POST", path, "-f", f"content={reaction}"])


def main(argv: list[str] | None = None, run: Runner = gh) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="wlindley/forecast")
    p.add_argument("--owner", default="wlindley")
    p.add_argument("--agent-login", action="append", default=[], dest="agent_logins")
    a = p.parse_args(argv)
    found = GitHubSource(a.repo, a.owner, run, agent_logins=a.agent_logins).pending()
    print(json.dumps([{"kind": t.kind.value, "number": t.number, "title": t.title,
                       "url": t.url} for t in found]))


if __name__ == "__main__":
    main()
