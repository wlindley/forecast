from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.boundaries import GhRunner
from issue_agent.manual_step_policy import MANUAL_STEP_LABEL, has_source_ref

_ISSUE_URL_RE = re.compile(r"/issues/(\d+)\s*$")
_LABEL_DESCRIPTION = "Manual steps required from repo owner"
_LABEL_COLOR = "D93F0B"


@contextmanager
def temp_body_file(body: str, *, prefix: str = "issue-agent-body-") -> Iterator[str]:
    fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix=".md")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
        yield tmp_path
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _parse_created_issue_number(stdout: str) -> int:
    match = _ISSUE_URL_RE.search(stdout.strip())
    if match is None:
        raise ValueError(f"could not parse created issue number from gh output: {stdout!r}")
    return int(match.group(1))


class GitHubManualStepClient:

    def __init__(self, repo: str, run: GhRunner) -> None:
        self._repo = require_non_empty_str(repo, "repo")
        self._run = run

    def comment_issue(self, number: int, body: str) -> None:
        require_pos_int(number, "issue number")
        require_non_empty_str(body, "comment body")
        with temp_body_file(body, prefix="manual-step-comment-") as tmp_path:
            self._run(["issue", "comment", str(number), "-R", self._repo, "--body-file", tmp_path])

    def reopen_issue(self, number: int) -> None:
        require_pos_int(number, "issue number")
        self._run(["issue", "reopen", str(number), "-R", self._repo])

    def _ensure_label(self) -> None:
        self._run([
            "label", "create", MANUAL_STEP_LABEL, "-R", self._repo,
            "--description", _LABEL_DESCRIPTION, "--color", _LABEL_COLOR, "--force",
        ])

    def open_manual_step_issue_for_source(self, source_ref: str) -> int | None:
        ref = require_non_empty_str(source_ref, "source_ref").strip()
        out = self._run([
            "issue", "list", "-R", self._repo, "--state", "open",
            "--label", MANUAL_STEP_LABEL, "--limit", "100", "--json", "number,body",
        ])
        matches = [
            int(item["number"])
            for item in json.loads(out)
            if isinstance(item, dict)
            and isinstance(item.get("number"), int)
            and has_source_ref(item.get("body") or "", ref)
        ]
        return min(matches) if matches else None

    def create_manual_step_issue(self, title: str, body: str, assignee: str) -> int:
        clean_title = require_non_empty_str(title, "issue title").strip()
        require_non_empty_str(body, "issue body")
        clean_assignee = require_non_empty_str(assignee, "assignee").strip()
        self._ensure_label()
        with temp_body_file(body, prefix="manual-step-issue-") as tmp_path:
            out = self._run([
                "issue", "create", "-R", self._repo,
                "--title", clean_title, "--assignee", clean_assignee,
                "--label", MANUAL_STEP_LABEL, "--body-file", tmp_path,
            ])
        return _parse_created_issue_number(out)
