"""Shared hand-written boundary fakes for `issue_agent` unit tests."""
from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from issue_agent.boundaries import (
    AgentRunner,
    GhRunner,
    GitRunner,
    MonotonicClock,
    RunResult,
    SubprocessExec,
    ThreadSource,
    WorkspaceFactory,
)
from issue_agent.thread import Thread


class ModelFakeRunner(AgentRunner):
    """`AgentRunner` fake returning a canned `RunResult` per requested model slug."""

    def __init__(self, results: Mapping[str | None, RunResult]) -> None:
        self._results = dict(results)
        self.calls: list[tuple[str, str, str | None]] = []

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        self.calls.append((prompt, cwd, model))
        return self._results[model]


class SequenceFakeRunner(AgentRunner):
    """Thread-safe `AgentRunner` fake yielding scripted `RunResult`s in sequence."""

    def __init__(self, results: Iterable[RunResult], *, events: list[str] | None = None) -> None:
        self._results = iter(results)
        self._events = events if events is not None else []
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        del model
        with self._lock:
            self.calls.append((prompt, cwd))
            self._events.append("run")
            return next(self._results)


class FakeExec(SubprocessExec):
    """Hand-written fake of `SubprocessExec`: records argv and replays one outcome."""

    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        raises: BaseException | None = None,
    ) -> None:
        self.calls: list[tuple[list[str], str, float]] = []
        self._done: subprocess.CompletedProcess[str] = subprocess.CompletedProcess([], returncode, stdout, stderr)
        self._raises = raises

    def __call__(self, argv: list[str], cwd: str, timeout: float) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, cwd, timeout))
        if self._raises is not None:
            raise self._raises
        return self._done


class FakeGh(GhRunner):
    """Hand-written fake of the external `gh` CLI boundary."""

    def __init__(
        self,
        issues: Iterable[dict[str, Any]] = (),
        prs: Iterable[dict[str, Any]] = (),
        api: Mapping[str, list[dict[str, Any]]] | None = None,
        pages: Mapping[str, list[list[dict[str, Any]]]] | None = None,
        objects: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        self.issues, self.prs = issues, prs
        self.calls: list[list[str]] = []
        self.pages = {path: [items] for path, items in (api or {}).items()} | dict(pages or {})
        self.objects = dict(objects or {})

    def __call__(self, args: list[str]) -> str:
        self.calls.append(args)
        if args[0] == "api":
            if "--method" in args:
                return "{}"
            path = args[-1].split("?")[0]
            if "--slurp" not in args:
                return json.dumps(self.objects.get(path, {}))
            return json.dumps(self.pages.get(path, [[]]))
        return json.dumps(list(self.issues if args[0] == "issue" else self.prs))


class ScriptedGh(GhRunner):
    """`GhRunner` fake returning scripted outputs/errors and capturing `--body-file` text."""

    def __init__(self, outcomes: Iterable[str | BaseException] = ()) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[str]] = []
        self.comment_bodies: list[str] = []

    def __call__(self, args: list[str]) -> str:
        self.calls.append(list(args))
        if "--body-file" in args:
            idx = args.index("--body-file")
            self.comment_bodies.append(Path(args[idx + 1]).read_text(encoding="utf-8"))
        if not self._outcomes:
            return ""
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeGit(GitRunner):
    """Hand-written fake of the git subprocess boundary."""

    def __init__(
        self,
        *,
        origin: str = "https://github.com/wlindley/forecast.git",
        config: Mapping[str, str] | None = None,
        fail_on: list[str] | None = None,
        config_rc: Mapping[str, int] | None = None,
    ) -> None:
        self.origin = origin
        self.config = dict(config or {})
        self.fail_on = fail_on
        self.config_rc = dict(config_rc or {})
        self.calls: list[tuple[list[str], str | None, Mapping[str, str] | None]] = []

    def __call__(
        self,
        argv: list[str],
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), cwd, env))
        if self.fail_on and argv[:len(self.fail_on)] == list(self.fail_on):
            return subprocess.CompletedProcess(argv, 128, "", "boom")
        if argv == ["remote", "get-url", "origin"]:
            return subprocess.CompletedProcess(argv, 0, self.origin + "\n", "")
        if argv[:3] == ["config", "--local", "--get"]:
            key = argv[3]
            if key in self.config_rc:
                return subprocess.CompletedProcess(argv, self.config_rc[key], "", "err")
            if key in self.config:
                return subprocess.CompletedProcess(argv, 0, self.config[key] + "\n", "")
            return subprocess.CompletedProcess(argv, 1, "", "")
        if argv[:2] == ["clone", "--local"]:
            Path(argv[3]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(argv, 0, "", "")


class FakeClock(MonotonicClock):
    """Thread-safe fake monotonic clock returning a controllable float."""

    def __init__(self, initial: float = 0.0) -> None:
        self._now = initial
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def set(self, value: float) -> None:
        with self._lock:
            self._now = value


class FakeWorkspace(WorkspaceFactory):
    """Recording `WorkspaceFactory` fake yielding synthetic `/work/<id>` paths."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.opened: list[str] = []
        self.closed: list[str] = []

    @contextmanager
    def open(self, thread_id: str) -> Iterator[str]:
        path = f"/work/{thread_id}"
        with self._lock:
            self.opened.append(path)
        try:
            yield path
        finally:
            with self._lock:
                self.closed.append(path)


class FakeSource(ThreadSource):
    """Scripted `ThreadSource` fake supporting multi-poll sequences and ack failures."""

    def __init__(
        self,
        threads: Iterable[Thread],
        *,
        events: list[str] | None = None,
        fail_ack: Iterable[int] = frozenset(),
        polls: Iterable[list[Thread] | Exception] | None = None,
    ) -> None:
        self._threads = list(threads)
        self._polls = list(polls) if polls is not None else None
        self._poll_idx = 0
        self._events = events if events is not None else []
        self._fail_ack = set(fail_ack)
        self.acked: list[int] = []
        self.poll_count = 0

    def pending(self) -> list[Thread]:
        self.poll_count += 1
        if self._polls is not None:
            idx = min(self._poll_idx, len(self._polls) - 1)
            self._poll_idx += 1
            item = self._polls[idx]
            if isinstance(item, Exception):
                raise item
            return list(item)
        return list(self._threads)

    def acknowledge(self, thread: Thread) -> None:
        self._events.append(f"ack:{thread.number}")
        if thread.number in self._fail_ack:
            raise RuntimeError("secret error body should not leak")
        self.acked.append(thread.number)
