"""Hand-written boundary fakes for `status_page` unit tests (no mock frameworks)."""
from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from forecast_common.clock import require_utc
from status_page.boundaries import (
    AgentRunRecord,
    CodeReviewSpendRecord,
    DeployReleaseSnapshot,
    GitHistoryReader,
    GitReader,
    HistoryStore,
    HttpFetcher,
    HttpFetchError,
    OpsDataReader,
    OpsQuotaSnapshot,
    SubprocessRunner,
    TestSuiteRunner,
    WorkflowRunRecord,
)
from status_page.boundaries.git_history import GitHistorySnapshot
from status_page.boundaries.test_runner import TestRunSnapshot
from status_page.codecs import validate_section_id
from status_page.models import GitMetadata, HistoryPoint, SectionSnapshot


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


class FakeRunCmd(SubprocessRunner):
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


class FakeHttpFetcher(HttpFetcher):
    """Deterministic `HttpFetcher` returning scripted response bodies by URL."""

    def __init__(self, responses: Mapping[str, str | Exception]) -> None:
        self._responses = dict(responses)
        self.calls: list[str] = []

    def fetch_text(self, url: str, *, timeout_seconds: float = 10.0) -> str:
        del timeout_seconds
        self.calls.append(url)
        if url not in self._responses:
            raise HttpFetchError(f"Unmocked URL: {url}")
        outcome = self._responses[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeOpsDataReader(OpsDataReader):
    """Deterministic `OpsDataReader` fake returning scripted telemetry."""

    def __init__(
        self,
        *,
        agent_runs: Sequence[AgentRunRecord] = (),
        code_review_spend: Sequence[CodeReviewSpendRecord] = (),
        quota: OpsQuotaSnapshot | None = None,
        release: DeployReleaseSnapshot | None = None,
        workflow_runs: Mapping[str, Sequence[WorkflowRunRecord] | None] | None = None,
    ) -> None:
        self._agent_runs = tuple(agent_runs)
        self._cr_spend = tuple(code_review_spend)
        self._quota = quota
        self._release = release
        self._workflow_runs = dict(workflow_runs or {})

    def read_agent_runs(self) -> tuple[AgentRunRecord, ...]:
        return self._agent_runs

    def read_code_review_spend(self) -> tuple[CodeReviewSpendRecord, ...]:
        return self._cr_spend

    def read_quota(self) -> OpsQuotaSnapshot | None:
        return self._quota

    def read_deploy_release(self) -> DeployReleaseSnapshot | None:
        return self._release

    def read_workflow_runs(
        self, workflow_file: str, *, limit: int = 20
    ) -> tuple[WorkflowRunRecord, ...] | None:
        if workflow_file not in self._workflow_runs:
            return None
        val = self._workflow_runs[workflow_file]
        return None if val is None else tuple(val[:limit])


class RoutingRunCmd(SubprocessRunner):
    """Fake `SubprocessRunner` routing responses by command prefix or substring."""

    def __init__(self, handler: Mapping[str, subprocess.CompletedProcess[str] | OSError]) -> None:
        self._handler = dict(handler)
        self.calls: list[tuple[str, ...]] = []

    def __call__(
        self, cmd: Sequence[str], *, cwd: Path | None = None, **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        del cwd
        argv = tuple(cmd)
        self.calls.append(argv)
        joined = " ".join(argv)
        for key, outcome in self._handler.items():
            if key in joined:
                if isinstance(outcome, OSError):
                    raise outcome
                return outcome
        return subprocess.CompletedProcess(argv, 1, "", "not configured")
