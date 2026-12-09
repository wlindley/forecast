"""Shared local git test helpers for `infra/status-page/tests/`.

User docs:
    Import `run_git`, `git_ok`, or `init_repo_pair` in `infra/status-page/tests/`
    to create deterministic bare-origin + working-clone pairs with test author env.

Maintainer docs:
    Stdlib-only test utility module. Contains zero fake classes; operates on real
    temporary local git repositories.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_GIT_ENV_OVERRIDES = {
    "GIT_AUTHOR_NAME": "Test Author",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test Author",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a git command in `cwd` with deterministic author/committer identity."""
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env={**os.environ, **_GIT_ENV_OVERRIDES},
        capture_output=True,
        text=True,
        check=False,
    )


def git_ok(cwd: Path, *args: str) -> str:
    """Run git in `cwd`, raising `AssertionError` on non-zero exit, and return stdout."""
    res = run_git(cwd, *args)
    if res.returncode != 0:
        raise AssertionError(f"git {args} failed: {res.stderr or res.stdout}")
    return res.stdout.strip()


def init_repo_pair(root: Path, *, readme_text: str = "# forecast\n") -> tuple[Path, Path]:
    """Create a bare `origin.git` remote and `work` clone with an initial `main` commit."""
    bare, work = root / "origin.git", root / "work"
    bare.mkdir()
    git_ok(bare, "init", "--bare", "--initial-branch=main")
    git_ok(root, "clone", str(bare), str(work))
    git_ok(work, "checkout", "-B", "main")
    (work / "README.md").write_text(readme_text, encoding="utf-8")
    git_ok(work, "add", "README.md")
    git_ok(work, "commit", "-m", "Initial commit")
    git_ok(work, "push", "-u", "origin", "main")
    return bare, work
