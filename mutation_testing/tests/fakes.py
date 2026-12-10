"""Hand-written ABC boundary fakes for `mutation_testing` unit tests."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from status_page import GitHistorySnapshot, GitMetadata

from mutation_testing.boundaries import (
    GitHistoryReader,
    GitReader,
    ModuleMutationOutcome,
    ModuleMutationRequest,
    MutationRunner,
    MutationToolInfo,
)


class FakeMutationRunner(MutationRunner):
    """Deterministic in-memory `MutationRunner` returning configured outcomes."""

    def __init__(
        self,
        outcomes: Mapping[str, ModuleMutationOutcome],
        *,
        tool: MutationToolInfo = MutationToolInfo("cosmic-ray", "8.3.9"),
        on_run: Callable[[ModuleMutationRequest], None] | None = None,
    ) -> None:
        self._outcomes = dict(outcomes)
        self._tool = tool
        self._on_run = on_run
        self.calls: list[ModuleMutationRequest] = []

    def tool_info(self) -> MutationToolInfo:
        return self._tool

    def run_module(self, request: ModuleMutationRequest) -> ModuleMutationOutcome:
        self.calls.append(request)
        if self._on_run is not None:
            self._on_run(request)
        return self._outcomes[request.module_path]


class FakeGitReader(GitReader):
    """Deterministic `GitReader` returning fixed `GitMetadata`."""

    def __init__(self, metadata: GitMetadata) -> None:
        self._metadata = metadata

    def read_head(self, repo_dir: Path) -> GitMetadata:
        return self._metadata


class FakeGitHistoryReader(GitHistoryReader):
    """Deterministic `GitHistoryReader` returning a fixed `GitHistorySnapshot`."""

    def __init__(self, snapshot: GitHistorySnapshot) -> None:
        self._snapshot = snapshot

    def read_history(self, repo_dir: Path, since_utc: datetime) -> GitHistorySnapshot:
        return self._snapshot
