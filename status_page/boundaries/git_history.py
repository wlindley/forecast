from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from forecast_common.clock import format_iso_utc, parse_iso_utc, require_utc
from forecast_common.subprocess_util import RunCommand
from forecast_common.validation import require_non_empty_str, require_non_neg_int


@dataclass(frozen=True)
class FileStat:

    path: str
    added: int
    deleted: int
    is_binary: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.path, "path")
        require_non_neg_int(self.added, "added")
        require_non_neg_int(self.deleted, "deleted")


@dataclass(frozen=True)
class CommitRecord:

    sha: str
    commit_time: datetime
    files: tuple[FileStat, ...]

    def __post_init__(self) -> None:
        require_non_empty_str(self.sha, "sha")
        object.__setattr__(self, "commit_time", require_utc(self.commit_time, "commit_time"))
        object.__setattr__(self, "files", tuple(self.files))


@dataclass(frozen=True)
class MergeDiffRecord:

    commit_sha: str
    commit_short_sha: str
    commit_subject: str
    is_merge_commit: bool
    diff_text: str


@dataclass(frozen=True)
class GitHistorySnapshot:

    is_shallow: bool
    oldest_commit_time: datetime | None
    commits_90d: tuple[CommitRecord, ...]
    latest_merge_diff: MergeDiffRecord | None

    def __post_init__(self) -> None:
        if self.oldest_commit_time is not None:
            object.__setattr__(self, "oldest_commit_time", require_utc(self.oldest_commit_time, "oldest_commit_time"))
        object.__setattr__(self, "commits_90d", tuple(self.commits_90d))


class GitHistoryReader(ABC):

    @abstractmethod
    def read_history(self, repo_dir: Path, since_utc: datetime) -> GitHistorySnapshot: ...


def parse_numstat_log(stdout: str) -> tuple[CommitRecord, ...]:
    commits: list[CommitRecord] = []
    cur_sha: str | None = None
    cur_time: datetime | None = None
    cur_files: list[FileStat] = []
    for raw_line in stdout.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("COMMIT:"):
            if cur_sha is not None and cur_time is not None:
                commits.append(CommitRecord(cur_sha, cur_time, tuple(cur_files)))
            sha, ts = line[len("COMMIT:"):].split("\t", 1)
            cur_sha, cur_time, cur_files = sha.strip(), parse_iso_utc(ts.strip(), "commit_time"), []
            continue
        parts = line.split("\t", 2)
        if len(parts) == 3 and cur_sha is not None:
            added_s, del_s, path = parts
            is_bin = added_s == "-" or del_s == "-"
            cur_files.append(FileStat(path, 0 if is_bin else int(added_s), 0 if is_bin else int(del_s), is_bin))
    if cur_sha is not None and cur_time is not None:
        commits.append(CommitRecord(cur_sha, cur_time, tuple(cur_files)))
    return tuple(commits)


class SubprocessGitHistoryReader(GitHistoryReader):

    def __init__(self, run_cmd: RunCommand = subprocess.run) -> None:
        self._run_cmd = run_cmd

    def _git(self, repo_dir: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str] | None:
        try:
            return self._run_cmd(("git", *args), cwd=repo_dir, capture_output=True, text=True, check=False)
        except OSError:
            return None

    def _oldest_commit_time(self, repo_dir: Path) -> datetime | None:
        proc = self._git(repo_dir, ("log", "--format=%cI", "HEAD"))
        if proc is None or proc.returncode != 0:
            return None
        times = [parse_iso_utc(ln.strip(), "commit_time") for ln in proc.stdout.splitlines() if ln.strip()]
        return min(times) if times else None

    def _read_latest_merge_diff(self, repo_dir: Path) -> MergeDiffRecord | None:
        merge_proc = self._git(repo_dir, ("log", "--merges", "-n", "1", "--format=%H%n%h%n%s", "HEAD"))
        if merge_proc is not None and merge_proc.returncode == 0:
            lines = [ln.strip() for ln in merge_proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 3:
                diff = self._git(repo_dir, ("diff", "--unified=0", f"{lines[0]}^1", lines[0]))
                if diff is not None and diff.returncode == 0:
                    return MergeDiffRecord(lines[0], lines[1], lines[2], True, diff.stdout)
        head_proc = self._git(repo_dir, ("log", "-n", "1", "--format=%H%n%h%n%s", "HEAD"))
        if head_proc is None or head_proc.returncode != 0:
            return None
        lines = [ln.strip() for ln in head_proc.stdout.splitlines() if ln.strip()]
        if len(lines) < 3:
            return None
        diff = self._git(repo_dir, ("diff", "--unified=0", "HEAD~1", "HEAD"))
        if diff is None or diff.returncode != 0:
            return None
        return MergeDiffRecord(lines[0], lines[1], lines[2], False, diff.stdout)

    def _is_head_shallow(self, repo_dir: Path) -> bool:
        shallow_proc = self._git(repo_dir, ("rev-parse", "--is-shallow-repository"))
        if shallow_proc is None or shallow_proc.returncode != 0 or shallow_proc.stdout.strip() != "true":
            return False
        path_proc = self._git(repo_dir, ("rev-parse", "--git-path", "shallow"))
        if path_proc is None or path_proc.returncode != 0 or not path_proc.stdout.strip():
            return True
        shallow_path = Path(path_proc.stdout.strip())
        if not shallow_path.is_absolute():
            shallow_path = repo_dir / shallow_path
        try:
            shallow_shas = {ln.strip() for ln in shallow_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        except OSError:
            return True
        if not shallow_shas:
            return False
        roots_proc = self._git(repo_dir, ("rev-list", "--max-parents=0", "HEAD"))
        if roots_proc is None or roots_proc.returncode != 0:
            return True
        head_roots = {ln.strip() for ln in roots_proc.stdout.splitlines() if ln.strip()}
        return bool(head_roots & shallow_shas)

    def read_history(self, repo_dir: Path, since_utc: datetime) -> GitHistorySnapshot:
        since_iso = format_iso_utc(require_utc(since_utc, "since_utc"))
        is_shallow = self._is_head_shallow(repo_dir)
        oldest = self._oldest_commit_time(repo_dir)
        log_proc = self._git(
            repo_dir, ("log", "--no-merges", f"--since={since_iso}", "--format=COMMIT:%H%x09%cI", "--numstat", "HEAD")
        )
        commits = parse_numstat_log(log_proc.stdout) if (log_proc is not None and log_proc.returncode == 0) else ()
        return GitHistorySnapshot(is_shallow, oldest, commits, self._read_latest_merge_diff(repo_dir))
