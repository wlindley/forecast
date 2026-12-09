"""Hand-written boundary fakes for `status_page` unit tests (no mock frameworks)."""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from status_page.boundaries.clock import Clock
from status_page.boundaries.git import GitReader
from status_page.boundaries.git_history import GitHistoryReader, GitHistorySnapshot
from status_page.boundaries.test_runner import TestRunSnapshot, TestSuiteRunner
from status_page.codecs import require_utc, validate_section_id
from status_page.history_store import HistoryStore
from status_page.models import GitMetadata, HistoryPoint, SectionSnapshot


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


class FakeGitHistoryReader(GitHistoryReader):
    """Deterministic `GitHistoryReader` returning a scripted `GitHistorySnapshot`."""

    def __init__(self, snapshot: GitHistorySnapshot) -> None:
        self._snapshot = snapshot
        self.calls: list[tuple[Path, datetime]] = []

    def read_history(self, repo_dir: Path, since_utc: datetime) -> GitHistorySnapshot:
        self.calls.append((repo_dir, since_utc))
        return self._snapshot


class FakeTestSuiteRunner(TestSuiteRunner):
    """Deterministic `TestSuiteRunner` returning a scripted `TestRunSnapshot`."""

    def __init__(self, snapshot: TestRunSnapshot) -> None:
        self._snapshot = snapshot
        self.calls: list[Path] = []

    def run(self, repo_dir: Path) -> TestRunSnapshot:
        self.calls.append(repo_dir)
        return self._snapshot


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


class InMemoryHistoryStore(HistoryStore):
    """In-memory `HistoryStore` fake for fast unit tests of collectors and builder."""

    def __init__(self) -> None:
        self._latest: dict[str, SectionSnapshot] = {}
        self._history: dict[str, list[HistoryPoint]] = {}
        self.meta_updated_at: datetime | None = None

    def load_latest(self, section_id: str) -> SectionSnapshot | None:
        return self._latest.get(validate_section_id(section_id))

    def save_latest(self, snapshot: SectionSnapshot) -> None:
        self._latest[snapshot.section_id] = snapshot

    def load_history(self, section_id: str) -> tuple[HistoryPoint, ...]:
        points = self._history.get(validate_section_id(section_id), [])
        return tuple(sorted(points, key=lambda pt: (pt.timestamp, pt.point_id)))

    def append_history(self, section_id: str, point: HistoryPoint) -> bool:
        safe_id = validate_section_id(section_id)
        bucket = self._history.setdefault(safe_id, [])
        if any(item.point_id == point.point_id for item in bucket):
            return False
        bucket.append(point)
        return True

    def write_meta(self, updated_at: datetime) -> None:
        self.meta_updated_at = require_utc(updated_at, "updated_at")
