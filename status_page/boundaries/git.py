"""Git metadata boundary ABC and thin `subprocess.run` adapter.

User docs:
    Use `SubprocessGitReader().read_head(repo_dir)` to inspect HEAD SHA,
    short SHA, and commit timestamp for `manifest.json` and Overview.

Maintainer docs:
    Depends only on `status_page.models` and `status_page.codecs`. Inject a
    custom `run_cmd` callable in unit tests rather than spawning real `git`.
"""
from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from status_page.codecs import parse_iso_utc
from status_page.models import GitMetadata

RunCommand = Callable[..., subprocess.CompletedProcess[str]]
_GIT_HEAD_CMD: tuple[str, ...] = ("git", "log", "-1", "--format=%H%n%h%n%cI", "HEAD")


class GitReadError(RuntimeError):
    """Raised when git HEAD metadata cannot be read or parsed."""


class GitReader(ABC):
    """Abstract boundary for reading repository HEAD metadata."""

    @abstractmethod
    def read_head(self, repo_dir: Path) -> GitMetadata: ...


class SubprocessGitReader(GitReader):
    """Thin `GitReader` invoking `git log -1` via `subprocess.run`."""

    def __init__(self, run_cmd: RunCommand = subprocess.run) -> None:
        self._run_cmd = run_cmd

    def read_head(self, repo_dir: Path) -> GitMetadata:
        try:
            proc = self._run_cmd(
                _GIT_HEAD_CMD,
                cwd=repo_dir,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise GitReadError(f"Failed to invoke git in {repo_dir}: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise GitReadError(f"git log failed (exit {proc.returncode}): {detail}")
        return _parse_git_output(proc.stdout)


def _parse_git_output(stdout: str) -> GitMetadata:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if len(lines) != 3:
        raise GitReadError(f"Expected 3 lines from git log, got {len(lines)}")
    sha, short_sha, commit_iso = lines
    try:
        commit_time = parse_iso_utc(commit_iso, "gitCommitTime")
        return GitMetadata(sha=sha, short_sha=short_sha, commit_time=commit_time)
    except ValueError as exc:
        raise GitReadError(f"Malformed git HEAD metadata: {exc}") from exc
