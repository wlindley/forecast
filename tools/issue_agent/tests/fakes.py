"""Shared hand-written boundary fakes for `issue_agent` unit tests."""
from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping

from issue_agent.boundaries import AgentRunner, RunResult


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
