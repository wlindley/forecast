"""Hand-written boundary fakes for `code_review` tests (zero mocks)."""
from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from code_review.boundaries import (
    CommandRunner,
    GitHistoryReader,
    GitReader,
    JudgeResult,
    JudgeRunner,
    QuotaReader,
)
from code_review.telemetry import QuotaUsage
from status_page import GitHistorySnapshot, GitMetadata


class FakeCommandRunner(CommandRunner):
    """Scripted `CommandRunner` recording every invoked argv/cwd without spawning subprocesses."""

    def __init__(self, responses: Sequence[subprocess.CompletedProcess[str] | BaseException]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[str, ...], Path]] = []

    def run(self, argv: Sequence[str], *, cwd: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
        self.calls.append((tuple(argv), cwd))
        if not self._responses:
            raise AssertionError(f"FakeCommandRunner exhausted on {argv!r}")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeJudgeRunner(JudgeRunner):
    """Deterministic `JudgeRunner` driven by a handler function or scripted result queue."""

    def __init__(
        self,
        handler: Callable[[str, Mapping[str, Any], str | None], JudgeResult] | None = None,
        results: Sequence[JudgeResult] = (),
    ) -> None:
        self._handler = handler
        self._results = list(results)
        self.calls: list[tuple[str, Mapping[str, Any], str | None]] = []

    def evaluate(self, prompt: str, json_schema: Mapping[str, Any], *, model: str | None = None) -> JudgeResult:
        self.calls.append((prompt, json_schema, model))
        if self._handler is not None:
            return self._handler(prompt, json_schema, model)
        if not self._results:
            raise AssertionError("FakeJudgeRunner exhausted")
        return self._results.pop(0)


class FakeQuotaReader(QuotaReader):
    """Deterministic `QuotaReader` returning scripted `QuotaUsage | None` values."""

    def __init__(self, snapshots: Sequence[QuotaUsage | None]) -> None:
        self._snapshots = list(snapshots)
        self.calls = 0

    def read_quota(self) -> QuotaUsage | None:
        self.calls += 1
        if len(self._snapshots) == 1:
            return self._snapshots[0]
        return self._snapshots.pop(0) if self._snapshots else None


class FakeGitReader(GitReader):
    """Deterministic `GitReader` returning scripted `GitMetadata`."""

    def __init__(self, metadata: GitMetadata) -> None:
        self._metadata = metadata
        self.calls: list[Path] = []

    def read_head(self, repo_dir: Path) -> GitMetadata:
        self.calls.append(repo_dir)
        return self._metadata


class FakeGitHistoryReader(GitHistoryReader):
    """Deterministic `GitHistoryReader` returning scripted `GitHistorySnapshot`."""
    def __init__(self, snapshot: GitHistorySnapshot) -> None:
        self._snapshot = snapshot
        self.calls: list[tuple[Path, datetime]] = []

    def read_history(self, repo_dir: Path, since_utc: datetime) -> GitHistorySnapshot:
        self.calls.append((repo_dir, since_utc))
        return self._snapshot
