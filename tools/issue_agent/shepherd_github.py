from __future__ import annotations

import subprocess

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.boundaries import GhRunner
from issue_agent.manual_step_github import temp_body_file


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
    _, sep, rest = tail.partition("\n")
    return rest if sep else tail


class GitHubShepherdClient:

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

    def approve_pr(self, number: int, body: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(body, "review body")
        with temp_body_file(body, prefix="shepherd-approve-") as tmp_path:
            self._run(["pr", "review", str(number), "-R", self._repo, "--approve", "--body-file", tmp_path])

    def comment_pr(self, number: int, body: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(body, "comment body")
        with temp_body_file(body, prefix="shepherd-comment-") as tmp_path:
            self._run(["pr", "comment", str(number), "-R", self._repo, "--body-file", tmp_path])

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
