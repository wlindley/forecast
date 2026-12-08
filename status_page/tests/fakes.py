"""Hand-written boundary fakes for `status_page` unit tests (no mock frameworks)."""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from status_page.boundaries.clock import Clock
from status_page.boundaries.git import GitReader
from status_page.models import GitMetadata


class FakeClock(Clock):
    """Deterministic UTC clock fake with manual advancement."""

    def __init__(self, now: datetime) -> None:
        self._now = now.astimezone(timezone.utc)

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now = self._now + timedelta(seconds=seconds)


class FakeGitReader(GitReader):
    """Deterministic `GitReader` returning a scripted `GitMetadata`."""

    def __init__(self, metadata: GitMetadata) -> None:
        self._metadata = metadata
        self.calls: list[Path] = []

    def read_head(self, repo_dir: Path) -> GitMetadata:
        self.calls.append(repo_dir)
        return self._metadata


class FakeRunCmd:
    """Fake `subprocess.run` callable returning a scripted `CompletedProcess` or error."""

    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        exc: OSError | None = None,
    ) -> None:
        self._returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._exc = exc
        self.calls: list[tuple[tuple[str, ...], Path | None]] = []

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((tuple(cmd), cwd))
        if self._exc is not None:
            raise self._exc
        return subprocess.CompletedProcess(
            args=tuple(cmd),
            returncode=self._returncode,
            stdout=self._stdout,
            stderr=self._stderr,
        )
