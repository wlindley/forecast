from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.manual_step_policy import MANUAL_STEP_LABEL
from issue_agent.post_merge_manual_step_policy import (
    ManualStepIssueRef,
    MergedPullRequest,
    collect_post_merge_actions,
    extract_manual_step_exemption,
    plan_post_merge_manual_step,
)

_LABEL_DESCRIPTION = "Manual steps required from repo owner"
_LABEL_COLOR = "D93F0B"


@dataclass(frozen=True)
class PostMergeResult:
    created_issue: int | None = None
    matched_issue: int | None = None
    exemption_reason: str | None = None


class PostMergeGitHubClient(ABC):
    @abstractmethod
    def fetch_pr(self, pr_number: int) -> MergedPullRequest: ...
    @abstractmethod
    def fetch_manual_step_issues(self) -> tuple[ManualStepIssueRef, ...]: ...
    @abstractmethod
    def ensure_manual_step_label(self) -> None: ...
    @abstractmethod
    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int: ...
    @abstractmethod
    def comment_pr(self, pr_number: int, body: str) -> None: ...


class GitHubRestPostMergeClient(PostMergeGitHubClient):

    def __init__(self, repo: str, token: str, *, timeout_s: float = 15.0) -> None:
        self._repo = require_non_empty_str(repo, "repo")
        self._token = require_non_empty_str(token, "token")
        self._timeout_s = timeout_s

    def _request_json(self, method: str, url: str, payload: dict[str, object] | None = None) -> object:
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "User-Agent": "forecast-post-merge-manual-step",
        }
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_paginated(self, path: str, *, query: str = "") -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        sep = "&" if query else ""
        for page in range(1, 11):
            url = f"https://api.github.com/repos/{self._repo}/{path}?{query}{sep}per_page=100&page={page}"
            raw = self._request_json("GET", url)
            if not isinstance(raw, list) or not raw:
                break
            items.extend(x for x in raw if isinstance(x, dict))
            if len(raw) < 100:
                break
        return items

    def fetch_pr(self, pr_number: int) -> MergedPullRequest:
        raw = self._request_json("GET", f"https://api.github.com/repos/{self._repo}/pulls/{pr_number}")
        if not isinstance(raw, dict):
            raise ValueError(f"unexpected pull request payload for #{pr_number}")
        files = self._get_paginated(f"pulls/{pr_number}/files")
        changed = tuple(str(f["filename"]) for f in files if isinstance(f.get("filename"), str))
        return MergedPullRequest(pr_number, str(raw.get("title") or f"PR #{pr_number}"), str(raw.get("body") or ""), changed)

    def fetch_manual_step_issues(self) -> tuple[ManualStepIssueRef, ...]:
        encoded = urllib.parse.urlencode({"labels": MANUAL_STEP_LABEL, "state": "all"})
        result: list[ManualStepIssueRef] = []
        for item in self._get_paginated("issues", query=encoded):
            num = item.get("number")
            if "pull_request" in item or not isinstance(num, int) or isinstance(num, bool):
                continue
            result.append(ManualStepIssueRef(num, str(item.get("body") or ""), str(item.get("state") or "")))
        return tuple(result)

    def ensure_manual_step_label(self) -> None:
        url = f"https://api.github.com/repos/{self._repo}/labels"
        payload: dict[str, object] = {"name": MANUAL_STEP_LABEL, "color": _LABEL_COLOR, "description": _LABEL_DESCRIPTION}
        try:
            self._request_json("POST", url, payload)
        except urllib.error.HTTPError as exc:
            if exc.code != 422:
                raise

    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int:
        url = f"https://api.github.com/repos/{self._repo}/issues"
        payload: dict[str, object] = {"title": title, "body": body, "assignees": [assignee], "labels": [MANUAL_STEP_LABEL]}
        raw = self._request_json("POST", url, payload)
        if not isinstance(raw, dict) or not isinstance(raw.get("number"), int):
            raise ValueError("unexpected create issue response from GitHub API")
        return int(raw["number"])

    def comment_pr(self, pr_number: int, body: str) -> None:
        self._request_json("POST", f"https://api.github.com/repos/{self._repo}/issues/{pr_number}/comments", {"body": body})


def parse_merged_event_pr_number(event_path: Path) -> int | None:
    data = json.loads(event_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("pull_request"), dict):
        raise ValueError(f"GitHub event payload missing pull_request object: {event_path}")
    pr = data["pull_request"]
    if pr.get("merged") is not True:
        return None
    num = pr.get("number")
    if not isinstance(num, int) or isinstance(num, bool):
        raise ValueError(f"GitHub event payload missing pull_request.number: {event_path}")
    return require_pos_int(num, "pull_request.number")


def run_post_merge_manual_step(
    pr_number: int,
    client: PostMergeGitHubClient,
    *,
    owner: str = "wlindley",
    out: TextIO = sys.stdout,
) -> PostMergeResult:
    pr = client.fetch_pr(pr_number)
    actions = collect_post_merge_actions(pr.changed_files, pr.body)
    issues = client.fetch_manual_step_issues() if (actions and extract_manual_step_exemption(pr.body) is None) else ()
    plan = plan_post_merge_manual_step(pr, issues)
    if not plan.should_create:
        reason = (
            f"already tracked by #{plan.matched_issue}" if plan.matched_issue is not None
            else f"exempted ({plan.exemption_reason})" if plan.exemption_reason is not None
            else "needs no post-merge manual steps"
        )
        print(f"post-merge manual-step: PR #{pr_number} {reason}", file=out)
        return PostMergeResult(matched_issue=plan.matched_issue, exemption_reason=plan.exemption_reason)
    client.ensure_manual_step_label()
    created = client.create_manual_step_issue(plan.title, plan.body, owner)
    client.comment_pr(pr_number, f"Tracked post-merge manual steps in #{created}.")
    print(f"post-merge manual-step: PR #{pr_number} created #{created}", file=out)
    return PostMergeResult(created_issue=created)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create post-merge manual-step issues for merged PRs.")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--owner", default="wlindley")
    p.add_argument("--pr-number", type=int, default=None)
    p.add_argument("--event-path", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, out: TextIO = sys.stdout, err: TextIO = sys.stderr) -> int:
    args = _parse_args(argv)
    token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if not args.repo or not token:
        print("post-merge manual-step: error: --repo and GH_TOKEN/GITHUB_TOKEN are required", file=err)
        return 2
    try:
        if args.pr_number is not None:
            pr_number: int | None = require_pos_int(args.pr_number, "pr_number")
        elif args.event_path is not None:
            pr_number = parse_merged_event_pr_number(args.event_path)
        else:
            raise ValueError("--pr-number or --event-path is required")
        if pr_number is None:
            print("post-merge manual-step: skipping closed unmerged PR", file=out)
            return 0
        run_post_merge_manual_step(pr_number, GitHubRestPostMergeClient(args.repo, token), owner=args.owner, out=out)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"post-merge manual-step: error: {exc}", file=err)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
