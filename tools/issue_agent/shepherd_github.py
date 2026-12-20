from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

from forecast_common.validation import require_non_empty_str, require_pos_int
from issue_agent.boundaries import GhRunner, StalePullRequestError
from issue_agent.manual_step_github import temp_body_file

_MERGE_RACE_MARKERS = (
    "not up to date",
    "base branch was modified",
    "head branch was modified",
    "expected head oid",
    "already merged",
)
_HEAD_MISMATCH_MARKERS = (
    "expected head oid",
    "head branch was modified",
)


def _error_text(exc: subprocess.CalledProcessError) -> str:
    return f"{exc.stderr or ''}\n{exc.stdout or ''}".lower()


def _is_merge_race(text: str) -> bool:
    return any(marker in text for marker in _MERGE_RACE_MARKERS)


def _is_auto_merge_already_enabled(text: str) -> bool:
    return "already" in text and "auto-merge" in text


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

    def __init__(
        self,
        repo: str,
        run: GhRunner,
        *,
        sleep: Callable[[float], None] = time.sleep,
        retry_delay_s: float = 1.0,
        max_head_mismatch_retries: int = 2,
    ) -> None:
        self._repo = require_non_empty_str(repo, "repo")
        self._run = run
        self._sleep = sleep
        self._retry_delay_s = retry_delay_s
        self._max_head_mismatch_retries = max_head_mismatch_retries

    def merge_pr(self, number: int, head_oid: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(head_oid, "head_oid")
        try:
            self._run([
                "pr", "merge", str(number), "-R", self._repo,
                "--merge", "--match-head-commit", head_oid,
            ])
        except subprocess.CalledProcessError as exc:
            if _is_merge_race(_error_text(exc)):
                raise StalePullRequestError(f"merge_pr raced for PR #{number}") from exc
            raise

    def enable_auto_merge(self, number: int, head_oid: str) -> None:
        require_pos_int(number, "pr number")
        require_non_empty_str(head_oid, "head_oid")
        argv = ["pr", "merge", str(number), "-R", self._repo, "--auto", "--merge", "--match-head-commit", head_oid]
        for attempt in range(self._max_head_mismatch_retries + 1):
            try:
                self._run(argv)
                return
            except subprocess.CalledProcessError as exc:
                text = _error_text(exc)
                if "clean status" in text:
                    self.merge_pr(number, head_oid)
                    return
                if _is_auto_merge_already_enabled(text):
                    return
                if "already merged" in text:
                    raise StalePullRequestError(f"PR #{number} already merged") from exc
                if any(m in text for m in _HEAD_MISMATCH_MARKERS):
                    if attempt < self._max_head_mismatch_retries:
                        self._sleep(self._retry_delay_s * (attempt + 1))
                        continue
                    raise StalePullRequestError(f"head mismatch enabling auto-merge for PR #{number}") from exc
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
