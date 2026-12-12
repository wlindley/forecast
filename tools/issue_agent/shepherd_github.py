"""GitHub CLI adapter for PR shepherding (merge, auto-merge, comments, job logs).

User docs:
    client = GitHubShepherdClient("wlindley/forecast", gh_run)
    client.merge_pr(42, head_oid)
    client.enable_auto_merge(42, head_oid)
    client.disable_auto_merge(42)
    client.comment_pr(42, body)
    tail = client.fetch_failed_job_log(check_run_id)

Maintainer docs:
    Implements `issue_agent.boundaries.ShepherdGitHub` behind an injectable
    `GhRunner` callable. Every merge/auto-merge call pins `--match-head-commit`
    so a stale push can never be merged silently. `enable_auto_merge` falls
    back to direct merge when GitHub reports the PR is already in clean status;
    `disable_auto_merge` treats "not enabled" as an idempotent no-op while
    propagating real API failures so callers abort before pushing non-trivial
    commits.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.boundaries import GhRunner


def _error_text(exc: subprocess.CalledProcessError) -> str:
    return f"{exc.stderr or ''}\n{exc.stdout or ''}".lower()


def _truncate_log_tail(raw: str, *, max_lines: int, max_bytes: int) -> str:
    require_pos_int(max_lines, "max_lines")
    require_pos_int(max_bytes, "max_bytes")
    lines = raw.splitlines()[-max_lines:]
    text = "\n".join(lines)
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    tail = encoded[-max_bytes:].decode("utf-8", errors="ignore")
    # Drop partial first line if slicing landed mid-line and another line follows.
    _, sep, rest = tail.partition("\n")
    return rest if sep else tail


class GitHubShepherdClient:
    """`ShepherdGitHub` implementation backed by `gh` CLI calls."""

    def __init__(self, repo: str, run: GhRunner) -> None:
        self._repo = require_non_empty_str(repo, "repo")
        self._run = run

    def merge_pr(self, number: int, head_oid: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(head_oid, "head_oid")
        self._run([
            "pr", "merge", str(number), "-R", self._repo,
            "--merge", "--match-head-commit", head_oid,
        ])

    def enable_auto_merge(self, number: int, head_oid: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(head_oid, "head_oid")
        try:
            self._run([
                "pr", "merge", str(number), "-R", self._repo,
                "--auto", "--merge", "--match-head-commit", head_oid,
            ])
        except subprocess.CalledProcessError as exc:
            # GitHub rejects --auto when all checks/approvals already satisfy merge rules.
            if "clean status" in _error_text(exc):
                self.merge_pr(number, head_oid)
                return
            raise

    def disable_auto_merge(self, number: int) -> None:
        require_pos_int(number, "pr number")
        try:
            self._run(["pr", "merge", str(number), "-R", self._repo, "--disable-auto"])
        except subprocess.CalledProcessError as exc:
            if "not enabled" in _error_text(exc):
                return
            raise

    def comment_pr(self, number: int, body: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(body, "comment body")
        fd, tmp_path = tempfile.mkstemp(prefix="shepherd-comment-", suffix=".md")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(body)
            self._run(["pr", "comment", str(number), "-R", self._repo, "--body-file", tmp_path])
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def fetch_failed_job_log(
        self,
        check_run_id: int,
        *,
        max_lines: int = 200,
        max_bytes: int = 12_288,
    ) -> str:
        require_pos_int(check_run_id, "check_run_id")
        raw = self._run(["api", f"repos/{self._repo}/actions/jobs/{check_run_id}/logs"])
        return _truncate_log_tail(raw, max_lines=max_lines, max_bytes=max_bytes)
