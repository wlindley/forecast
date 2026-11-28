"""GitHub adapter + CLI: list threads awaiting an agent response.

User docs:
    python3 -m issue_agent.github_source [--repo OWNER/REPO] [--owner LOGIN]
    (run with `tools/` on PYTHONPATH). Prints a JSON array of
    {kind, number, title, url} for pending threads; `[]` means nothing to do.

Maintainer docs:
    Only issues/PRs *authored by the owner* are fetched (third-party threads
    are ignored per the trust boundary). PRs are further limited to ones the
    agent opened, identified by MARKER in the PR body. All GitHub I/O lives
    here, behind the injectable `run` callable, keeping `thread` pure.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from typing import Callable

from issue_agent.thread import MARKER, Entry, Kind, Thread, Trust, pending

Runner = Callable[[list[str]], str]


def gh(args: list[str]) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def _entry(raw: dict) -> Entry:
    when = raw.get("createdAt") or raw.get("submitted_at") or raw.get("created_at")
    author = raw.get("author") or raw.get("user") or {}
    return Entry(author.get("login", ""), raw.get("body") or "",
                 datetime.fromisoformat(when.replace("Z", "+00:00")))


class GitHubSource:
    def __init__(self, repo: str, owner: str, run: Runner = gh):
        self._repo, self._owner, self._run = repo, owner, run

    def _list(self, noun: str, fields: str) -> list[dict]:
        out = self._run([noun, "list", "-R", self._repo, "--state", "open",
                         "--author", self._owner, "--limit", "100", "--json", fields])
        return json.loads(out)

    def _api(self, path: str) -> list[dict]:
        # --slurp wraps each page in an outer array; flatten so nothing past page 1 is lost.
        out = self._run(["api", "--paginate", "--slurp", f"repos/{self._repo}/{path}?per_page=100"])
        return [item for page in json.loads(out) for item in page]

    def _thread(self, kind: Kind, raw: dict, extra: list[dict]) -> Thread:
        entries = [_entry(raw), *map(_entry, extra)]
        return Thread(kind, raw["number"], raw["title"], raw["url"], tuple(entries))

    def issues(self) -> list[Thread]:
        raws = self._list("issue", "number,title,url,author,body,createdAt")
        return [self._thread(Kind.ISSUE, r, self._api(f"issues/{r['number']}/comments"))
                for r in raws]

    def _pr_entries(self, number: int) -> list[dict]:
        # Drafts (no submitted_at) aren't published; empty-body reviews (bare
        # approvals carrying inline comments) are noise.
        reviews = [v for v in self._api(f"pulls/{number}/reviews")
                   if v.get("submitted_at") and v.get("body")]
        return [*self._api(f"issues/{number}/comments"), *reviews,
                *self._api(f"pulls/{number}/comments")]

    def pull_requests(self) -> list[Thread]:
        fields = "number,title,url,author,body,createdAt"
        raws = [r for r in self._list("pr", fields) if MARKER in (r.get("body") or "")]
        return [self._thread(Kind.PULL_REQUEST, r, self._pr_entries(r["number"])) for r in raws]

    def pending(self) -> list[Thread]:
        return pending([*self.issues(), *self.pull_requests()], Trust(self._owner))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="wlindley/forecast")
    p.add_argument("--owner", default="wlindley")
    a = p.parse_args(argv)
    found = GitHubSource(a.repo, a.owner).pending()
    print(json.dumps([{"kind": t.kind.value, "number": t.number, "title": t.title,
                       "url": t.url} for t in found]))


if __name__ == "__main__":
    main()
