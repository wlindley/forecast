from __future__ import annotations

import argparse
import json
import subprocess
from typing import Callable, Iterable, Mapping

from forecast_common.clock import parse_iso_utc
from issue_agent.boundaries import EnvFactory, GhRunner
from issue_agent.manual_step_policy import (
    MANUAL_STEP_LABEL,
    ClosedManualStepIssue,
    is_manual_step_issue,
    latest_verification_closed_at,
)
from issue_agent.shepherd_policy import (
    GITHUB_ACTIONS_APP_ID,
    REQUIRED_CHECK_NAME,
    CheckStatus,
    PullRequestState,
    ReviewDecision,
    ReviewState,
    latest_owner_approval,
)
from issue_agent.thread import (
    MARKER, CodeLocation, Entry, EntryKind, Kind, Thread, Trust, pending,
)

SEEN_REACTION = "eyes"
_REVIEW_STATES: frozenset[str] = frozenset({s.value for s in ReviewState})
_PR_STATE_FIELDS = (
    "number,title,url,author,body,createdAt,"
    "headRefName,headRefOid,baseRefName,isDraft,isCrossRepository,autoMergeRequest"
)
_OPEN_ISSUE_FIELDS = "number,title,url,author,body,createdAt,labels"
_CLOSED_MANUAL_STEP_FIELDS = "number,title,url,author,body,createdAt,closedAt,labels,stateReason"

Runner = GhRunner


def gh(args: list[str], *, env: Mapping[str, str] | None = None) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, env=env).stdout


def make_gh_runner(
    env_factory: EnvFactory,
    *,
    run: Callable[..., str] = gh,
) -> Runner:
    def _run(args: list[str]) -> str:
        return run(args, env=env_factory())
    return _run


def _login(author: dict) -> str:
    login = author.get("login", "")
    return login.removeprefix("app/") + "[bot]" if author.get("is_bot") else login


def _label_names(raw: dict) -> frozenset[str]:
    names: set[str] = set()
    for item in raw.get("labels") or ():
        if isinstance(item, str) and item.strip():
            names.add(item.strip())
        elif isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
            names.add(item["name"].strip())
    return frozenset(names)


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


def _review_decision(raw: dict) -> ReviewDecision | None:
    when = raw.get("submitted_at")
    state = raw.get("state")
    review_id = _pos_int(raw.get("id"))
    author = _login(raw.get("user") or {})
    if not when or state not in _REVIEW_STATES or review_id is None or not author:
        return None
    return ReviewDecision(author, ReviewState(state), parse_iso_utc(when, "submitted_at"), review_id)


def _parse_check_runs(payload: dict) -> tuple[CheckStatus, int | None]:
    runs = [
        r for r in (payload.get("check_runs") or ())
        if isinstance(r, dict)
        and (r.get("app") or {}).get("id") == GITHUB_ACTIONS_APP_ID
        and r.get("name") == REQUIRED_CHECK_NAME
        and _pos_int(r.get("id")) is not None
    ]
    if not runs:
        return CheckStatus.PENDING, None
    latest = max(runs, key=lambda r: int(r["id"]))
    if latest.get("status") != "completed":
        return CheckStatus.PENDING, None
    if latest.get("conclusion") == "success":
        return CheckStatus.PASSED, None
    return CheckStatus.FAILED, int(latest["id"])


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

    def _list(self, noun: str, fields: str, *filters: str, state: str = "open") -> list[dict]:
        out = self._run([noun, "list", "-R", self._repo, "--state", state, *filters,
                         "--limit", "100", "--json", fields])
        return json.loads(out)

    def _api(self, path: str) -> list[dict]:
        out = self._run(["api", "--paginate", "--slurp", f"repos/{self._repo}/{path}?per_page=100"])
        return [item for page in json.loads(out) for item in page]

    def _api_obj(self, path: str) -> dict:
        return json.loads(self._run(["api", f"repos/{self._repo}/{path}"]))

    def _entries(self, path: str, kind: EntryKind) -> list[Entry]:
        return [_entry(item, kind) for item in self._api(path)]

    def _thread(
        self, kind: Kind, raw: dict, extra: list[Entry], *, manual_step: bool = False, mention_only: bool = False,
    ) -> Thread:
        entries = (_entry(raw, EntryKind.ISSUE_BODY), *extra)
        return Thread(
            kind, raw["number"], raw["title"], raw["url"], entries, manual_step=manual_step, mention_only=mention_only,
        )

    def _open_issue_raws(self) -> list[dict]:
        owner_raws = self._list("issue", _OPEN_ISSUE_FIELDS, "--author", self._owner)
        manual_raws = self._list("issue", _OPEN_ISSUE_FIELDS, "--label", MANUAL_STEP_LABEL)
        by_number: dict[int, dict] = {}
        for raw in (*owner_raws, *manual_raws):
            by_number.setdefault(raw["number"], raw)
        return list(by_number.values())

    def issues(self) -> list[Thread]:
        threads: list[Thread] = []
        for raw in self._open_issue_raws():
            if not self._trust.admits(_entry(raw, EntryKind.ISSUE_BODY)):
                continue
            manual_step = is_manual_step_issue(raw.get("body") or "", _label_names(raw))
            comments = self._entries(f"issues/{raw['number']}/comments", EntryKind.ISSUE_COMMENT)
            threads.append(self._thread(Kind.ISSUE, raw, comments, manual_step=manual_step))
        return threads

    def _build_closed_manual_step(self, raw: dict) -> ClosedManualStepIssue | None:
        closed_raw = raw.get("closedAt")
        labels = _label_names(raw)
        if not isinstance(closed_raw, str) or not closed_raw.strip():
            return None
        if not is_manual_step_issue(raw.get("body") or "", labels):
            return None
        if not self._trust.admits(_entry(raw, EntryKind.ISSUE_BODY)):
            return None
        reason = raw.get("stateReason") if isinstance(raw.get("stateReason"), str) else None
        if (reason or "").strip().upper() == "NOT_PLANNED":
            return None
        closed_at = parse_iso_utc(closed_raw, "closedAt")
        comments = self._entries(f"issues/{raw['number']}/comments", EntryKind.ISSUE_COMMENT)
        thread = self._thread(Kind.ISSUE, raw, comments, manual_step=True)
        verified_at = latest_verification_closed_at(thread, self._trust)
        if verified_at is not None and verified_at >= closed_at:
            return None
        detail = self._api_obj(f"issues/{raw['number']}")
        closed_by_raw = detail.get("closed_by")
        closed_by = _login(closed_by_raw) if isinstance(closed_by_raw, dict) else ""
        return ClosedManualStepIssue(thread, labels, closed_at, closed_by or None, reason)

    def closed_manual_step_issues(self) -> list[ClosedManualStepIssue]:
        raws = self._list("issue", _CLOSED_MANUAL_STEP_FIELDS, "--label", MANUAL_STEP_LABEL, state="closed")
        return [item for r in raws if (item := self._build_closed_manual_step(r)) is not None]

    def _pr_entries_and_decisions(self, number: int) -> tuple[list[Entry], tuple[ReviewDecision, ...]]:
        raw_reviews = self._api(f"pulls/{number}/reviews")
        review_entries = [_entry(v, EntryKind.REVIEW) for v in raw_reviews
                          if v.get("submitted_at") and v.get("body")]
        decisions = tuple(d for v in raw_reviews if (d := _review_decision(v)) is not None)
        entries = [
            *self._entries(f"issues/{number}/comments", EntryKind.ISSUE_COMMENT),
            *review_entries,
            *self._entries(f"pulls/{number}/comments", EntryKind.REVIEW_COMMENT),
        ]
        return entries, decisions

    def _opened_by_agent(self, raw: dict) -> bool:
        return MARKER in (raw.get("body") or "") and self._trust.admits(_entry(raw))

    def _opened_by_owner(self, raw: dict) -> bool:
        return _login(raw.get("author") or {}) == self._owner

    def _is_shepherd_pr(self, raw: dict) -> bool:
        return self._opened_by_agent(raw) or self._opened_by_owner(raw)

    def pull_requests(self) -> list[Thread]:
        fields = "number,title,url,author,body,createdAt"
        raws = filter(self._is_shepherd_pr, self._list("pr", fields))
        return [
            self._thread(
                Kind.PULL_REQUEST, r, self._pr_entries_and_decisions(r["number"])[0],
                mention_only=not self._opened_by_agent(r),
            )
            for r in raws
        ]

    def _build_pr_state(self, raw: dict) -> PullRequestState:
        entries, decisions = self._pr_entries_and_decisions(raw["number"])
        thread = self._thread(Kind.PULL_REQUEST, raw, entries, mention_only=not self._opened_by_agent(raw))
        state = PullRequestState(
            thread=thread,
            head_ref=raw["headRefName"],
            head_oid=raw["headRefOid"],
            base_ref=raw["baseRefName"],
            is_draft=bool(raw.get("isDraft")),
            is_cross_repo=bool(raw.get("isCrossRepository")),
            auto_merge_enabled=raw.get("autoMergeRequest") is not None,
            reviews=decisions,
            check_status=CheckStatus.PENDING,
        )
        if state.is_draft or state.is_cross_repo or state.base_ref != "main":
            return state
        if latest_owner_approval(state, self._trust) is None:
            return state
        payload = self._api_obj(
            f"commits/{state.head_oid}/check-runs?check_name={REQUIRED_CHECK_NAME}&per_page=100"
        )
        check_status, failed_id = _parse_check_runs(payload)
        return PullRequestState(
            thread=thread, head_ref=state.head_ref, head_oid=state.head_oid,
            base_ref=state.base_ref, is_draft=False, is_cross_repo=False,
            auto_merge_enabled=state.auto_merge_enabled, reviews=decisions,
            check_status=check_status, failed_check_run_id=failed_id,
        )

    def pull_request_states(self) -> list[PullRequestState]:
        raws = filter(self._is_shepherd_pr, self._list("pr", _PR_STATE_FIELDS))
        return [self._build_pr_state(r) for r in raws]

    def main_head_oid(self) -> str:
        return str(self._api_obj("git/ref/heads/main")["object"]["sha"])

    def pending(self) -> list[Thread]:
        return pending([*self.issues(), *self.pull_requests()], self._trust)

    def acknowledge(self, thread: Thread, reaction: str = SEEN_REACTION) -> None:
        for entry in thread.unanswered_requests(self._trust):
            path = _reaction_path(self._repo, thread, entry)
            if path is not None:
                self._run(["api", "--method", "POST", path, "-f", f"content={reaction}"])


def main(argv: list[str] | None = None, run: Runner = gh) -> None:
    p = argparse.ArgumentParser(description="Find pending GitHub issues and PRs.")
    p.add_argument("--repo", default="wlindley/forecast")
    p.add_argument("--owner", default="wlindley")
    p.add_argument("--agent-login", action="append", default=[], dest="agent_logins")
    a = p.parse_args(argv)
    found = GitHubSource(a.repo, a.owner, run, agent_logins=a.agent_logins).pending()
    print(json.dumps([{"kind": t.kind.value, "number": t.number, "title": t.title,
                       "url": t.url} for t in found]))


if __name__ == "__main__":
    main()
