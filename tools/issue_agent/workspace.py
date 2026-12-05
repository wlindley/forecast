"""Per-thread git workspace isolation using ephemeral local clones.

User docs:
    ws = GitCloneWorkspace(source_cwd, env_factory=env_factory)
    with ws.open("issue-20") as work_cwd:
        # Isolated git checkout with origin URL, bot git config, and fresh fetch.
        ...
    # Temporary clone is removed automatically on exit (normal or exception).

Maintainer docs:
    Local hardlinked clones (`git clone --local`) are used instead of
    `git worktree` because worktrees forbid checking out `main` in two
    workers simultaneously (breaking worker cleanup) and share `.git` lock
    files (`FETCH_HEAD`, `packed-refs.lock`). Only the local config keys
    written by `.github/workflows/issue-agent.yml` are copied so each worker
    authenticates pushes and commits identically to the primary checkout.
    All git subprocess I/O sits behind the injectable `GitRun` boundary.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, ContextManager, Iterator, Mapping, Protocol

EnvFactory = Callable[[], Mapping[str, str]]
GitRun = Callable[[list[str], str | None, Mapping[str, str] | None], subprocess.CompletedProcess]

COPIED_CONFIG_KEYS = (
    "user.name",
    "user.email",
    "credential.https://github.com.helper",
)
_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]+")


class WorkspaceFactory(Protocol):
    def open(self, thread_id: str) -> ContextManager[str]: ...


def git_run(
    argv: list[str],
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *argv], cwd=cwd, env=env, capture_output=True, text=True)


def _require_non_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _sanitize_id(thread_id: str) -> str:
    cleaned = _SAFE_ID.sub("-", thread_id).strip("-")
    return cleaned or "work"


class StaticWorkspace:
    """WorkspaceFactory yielding a fixed directory without cloning."""

    def __init__(self, cwd: str):
        self._cwd = _require_non_empty(cwd, "cwd")

    @contextmanager
    def open(self, thread_id: str) -> Iterator[str]:
        yield self._cwd


class GitCloneWorkspace:
    """WorkspaceFactory creating an isolated local clone per thread."""

    def __init__(
        self,
        source_cwd: str,
        *,
        run: GitRun = git_run,
        env_factory: EnvFactory | None = None,
        base_dir: str | None = None,
    ):
        self._source_cwd = _require_non_empty(source_cwd, "source_cwd")
        self._run = run
        self._env_factory = env_factory
        self._base_dir = base_dir

    def _exec(self, argv: list[str], cwd: str | None) -> subprocess.CompletedProcess:
        env = self._env_factory() if self._env_factory is not None else None
        return self._run(argv, cwd, env)

    def _checked(self, argv: list[str], cwd: str | None) -> str:
        done = self._exec(argv, cwd)
        if done.returncode != 0:
            raise RuntimeError(f"git {argv[0]} failed (exit {done.returncode})")
        return done.stdout.strip()

    def _local_config(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for key in COPIED_CONFIG_KEYS:
            done = self._exec(["config", "--local", "--get", key], self._source_cwd)
            if done.returncode == 0 and done.stdout.strip():
                values[key] = done.stdout.strip()
            elif done.returncode != 1:
                # git config exits 1 when a key is absent; anything else is a real error.
                raise RuntimeError(f"git config --get {key} failed (exit {done.returncode})")
        return values

    def _prepare(self, clone_dir: str) -> None:
        origin_url = self._checked(["remote", "get-url", "origin"], self._source_cwd)
        if not origin_url:
            raise RuntimeError("source repository has no origin URL")
        copied = self._local_config()
        self._checked(["clone", "--local", self._source_cwd, clone_dir], cwd=None)
        self._checked(["remote", "set-url", "origin", origin_url], cwd=clone_dir)
        for key, value in copied.items():
            self._checked(["config", "--local", key, value], cwd=clone_dir)
        self._checked(["fetch", "origin"], cwd=clone_dir)

    @contextmanager
    def open(self, thread_id: str) -> Iterator[str]:
        root = tempfile.mkdtemp(prefix=f"issue-agent-{_sanitize_id(thread_id)}-",
                                dir=self._base_dir)
        clone_dir = str(Path(root) / "repo")
        try:
            self._prepare(clone_dir)
            yield clone_dir
        finally:
            shutil.rmtree(root, ignore_errors=True)
