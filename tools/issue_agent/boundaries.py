"""External boundary protocols for the `issue_agent` harness.

User docs:
    Import boundary protocols (`AgentRunner`, `SubprocessExec`, `GhRunner`,
    `GitRunner`, `WorkspaceFactory`, `ThreadSource`, `MonotonicClock`) and
    `RunResult` when typing production adapters or writing hand-written fakes.

Maintainer docs:
    Depends only on `issue_agent.thread` and Python stdlib so every higher
    module (`agy_runner`, `github_source`, `workspace`, `model_policy`,
    `smoke`, `dispatch`) and `tests/fakes.py` share one acyclic boundary
    contract layer.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ContextManager, Protocol

from issue_agent.thread import Thread

EnvFactory = Callable[[], Mapping[str, str]]


@dataclass(frozen=True)
class RunResult:
    ok: bool
    error: str = ""
    usage: Mapping[str, Any] = field(default_factory=dict)
    output: str = ""
    model: str | None = None


class AgentRunner(Protocol):
    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult: ...


class SubprocessExec(Protocol):
    def __call__(self, argv: list[str], cwd: str, timeout: float) -> subprocess.CompletedProcess[Any]: ...


class GhRunner(Protocol):
    def __call__(self, args: list[str]) -> str: ...


class GitRunner(Protocol):
    def __call__(
        self,
        argv: list[str],
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[Any]: ...


class WorkspaceFactory(Protocol):
    def open(self, thread_id: str) -> ContextManager[str]: ...


class ThreadSource(Protocol):
    def pending(self) -> list[Thread]: ...
    def acknowledge(self, thread: Thread) -> None: ...


class MonotonicClock(Protocol):
    def __call__(self) -> float: ...
