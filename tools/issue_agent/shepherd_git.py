from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from typing import Any

from issue_agent.boundaries import (
    EnvFactory,
    GitRunner,
    MergeOutcomeKind,
    ResolvedTreeState,
    StalePullRequestError,
)
from issue_agent.conflict_check import (
    DEFAULT_MARKER_SIZE,
    Diff3File,
    MergeSnapshot,
    StructuralConflict,
    parse_diff3,
)
from issue_agent.conflict_test_guard import is_test_only_path
from issue_agent.workspace import git_run

_REGULAR_MODES: frozenset[str] = frozenset({"100644", "100755"})
BlobReader = Callable[[str, str], bytes]


def _default_read_blob(cwd: str, oid: str) -> bytes:
    done = subprocess.run(["git", "cat-file", "blob", oid], cwd=cwd, check=True, capture_output=True)
    return done.stdout


def _parse_ls_files_s(raw: str) -> tuple[dict[str, tuple[str, str]], dict[str, dict[int, tuple[str, str]]]]:
    clean: dict[str, tuple[str, str]] = {}
    unmerged: dict[str, dict[int, tuple[str, str]]] = {}
    for entry in raw.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, oid, stage_str = meta.split()
        stage = int(stage_str)
        if stage == 0:
            clean[path] = (mode, oid)
        else:
            unmerged.setdefault(path, {})[stage] = (mode, oid)
    return clean, unmerged


def _parse_ls_tree(raw: str) -> dict[str, tuple[str, str]]:
    blobs: dict[str, tuple[str, str]] = {}
    for entry in raw.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, _kind, oid = meta.split()
        blobs[path] = (mode, oid)
    return blobs


def _is_identical_add_add(stages: dict[int, tuple[str, str]]) -> bool:
    if set(stages) != {2, 3}:
        return False
    return stages[2] == stages[3] and stages[2][0] in _REGULAR_MODES


def _structural_reason(stages: dict[int, tuple[str, str]]) -> str | None:
    if _is_identical_add_add(stages):
        return None
    if set(stages) != {1, 2, 3}:
        if 1 not in stages and 2 in stages and 3 in stages:
            return "add/add conflict"
        return "delete/modify conflict"
    modes = {stages[s][0] for s in (1, 2, 3)}
    if len(modes) != 1 or not (modes <= _REGULAR_MODES):
        return "mode or non-regular-file conflict"
    return None


class GitShepherdRepo:

    def __init__(
        self,
        *,
        run: GitRunner = git_run,
        env_factory: EnvFactory | None = None,
        read_blob: BlobReader = _default_read_blob,
    ) -> None:
        self._run = run
        self._env_factory = env_factory
        self._read_blob = read_blob

    def _exec(self, argv: list[str], cwd: str) -> subprocess.CompletedProcess[Any]:
        env = self._env_factory() if self._env_factory is not None else None
        return self._run(argv, cwd, env)

    def _checked(self, argv: list[str], cwd: str) -> str:
        done = self._exec(argv, cwd)
        if done.returncode != 0:
            detail = (str(done.stderr or "") or str(done.stdout or "")).strip()
            suffix = f": {detail[:200]}" if detail else ""
            raise RuntimeError(f"git {argv[0]} failed (exit {done.returncode}){suffix}")
        return str(done.stdout)

    def _has_merge_head(self, cwd: str) -> bool:
        return self._exec(["rev-parse", "--verify", "-q", "MERGE_HEAD"], cwd).returncode == 0

    def checkout_branch(self, cwd: str, branch: str) -> str:
        if self._exec(["rev-parse", "--verify", "-q", f"refs/remotes/origin/{branch}"], cwd).returncode != 0:
            raise StalePullRequestError(f"remote branch origin/{branch} not found")
        self._checked(["checkout", "-B", branch, f"origin/{branch}"], cwd)
        return self._checked(["rev-parse", "HEAD"], cwd).strip()

    def is_ancestor(self, cwd: str, ancestor: str, descendant: str) -> bool:
        done = self._exec(["merge-base", "--is-ancestor", ancestor, descendant], cwd)
        if done.returncode in (0, 1):
            return done.returncode == 0
        raise RuntimeError(f"git merge-base failed (exit {done.returncode})")

    def changed_files(self, cwd: str, rev_range: str) -> tuple[str, ...]:
        out = self._checked(["diff", "--name-only", "-z", rev_range], cwd)
        return tuple(p for p in out.split("\0") if p)

    def start_merge(self, cwd: str, target_ref: str) -> MergeOutcomeKind:
        done = self._exec(["-c", "merge.conflictStyle=diff3", "merge", "--no-commit", "--no-ff", target_ref], cwd)
        if done.returncode == 0:
            return MergeOutcomeKind.CLEAN
        if self._has_merge_head(cwd) or self._checked(["ls-files", "-u", "-z"], cwd):
            return MergeOutcomeKind.CONFLICT
        raise RuntimeError(f"git merge failed unexpectedly (exit {done.returncode})")

    def _build_diff3(
        self, cwd: str, path: str, stages: dict[int, tuple[str, str]]
    ) -> Diff3File | tuple[str, str] | StructuralConflict:
        reason = _structural_reason(stages)
        if reason is not None:
            return StructuralConflict(path, reason)
        if _is_identical_add_add(stages):
            if b"\x00" in self._read_blob(cwd, stages[2][1]):
                return StructuralConflict(path, "binary conflict")
            return stages[2]
        for stage in (1, 2, 3):
            if b"\x00" in self._read_blob(cwd, stages[stage][1]):
                return StructuralConflict(path, "binary conflict")
        done = self._exec([
            "merge-file", "-p", "--diff3", "--object-id",
            f"--marker-size={DEFAULT_MARKER_SIZE}",
            stages[2][1], stages[1][1], stages[3][1],
        ], cwd)
        if done.returncode < 0 or done.returncode > 127:
            return StructuralConflict(path, "git merge-file failed")
        parsed = parse_diff3(str(done.stdout), marker_size=DEFAULT_MARKER_SIZE)
        return parsed if parsed is not None else StructuralConflict(path, "malformed diff3 output")

    def snapshot_merge(self, cwd: str, ours_sha: str, theirs_sha: str) -> MergeSnapshot:
        base_sha = self._checked(["merge-base", ours_sha, theirs_sha], cwd).strip()
        clean_blobs, unmerged = _parse_ls_files_s(self._checked(["ls-files", "-s", "-z"], cwd))
        structural: list[StructuralConflict] = []
        diff3_files: dict[str, Diff3File] = {}
        conflicted_modes: dict[str, str] = {}
        identical_add_blobs: dict[str, tuple[str, str]] = {}
        for path in sorted(unmerged):
            result = self._build_diff3(cwd, path, unmerged[path])
            if isinstance(result, StructuralConflict):
                structural.append(result)
            elif isinstance(result, tuple):
                identical_add_blobs[path] = result
                conflicted_modes[path] = result[0]
            else:
                diff3_files[path] = result
                conflicted_modes[path] = unmerged[path][2][0]
        return MergeSnapshot(
            ours_sha=ours_sha,
            theirs_sha=theirs_sha,
            base_sha=base_sha,
            clean_blobs=clean_blobs,
            conflicted_paths=frozenset(unmerged),
            structural_conflicts=tuple(structural),
            diff3_files=diff3_files,
            conflicted_modes=conflicted_modes,
            identical_add_blobs=identical_add_blobs,
        )

    def commit_merge(self, cwd: str) -> str:
        if self._has_merge_head(cwd):
            self._checked(["add", "-A"], cwd)
            self._checked(["commit", "--no-edit"], cwd)
        return self._checked(["rev-parse", "HEAD"], cwd).strip()

    def inspect_resolution(
        self,
        cwd: str,
        conflicted_paths: frozenset[str],
        clean_blobs: Mapping[str, tuple[str, str]] | None = None,
    ) -> ResolvedTreeState:
        head_oid = self._checked(["rev-parse", "HEAD"], cwd).strip()
        rev_line = self._checked(["rev-list", "--parents", "-n", "1", "HEAD"], cwd).strip().split()
        parents = tuple(rev_line[1:])
        blobs = _parse_ls_tree(self._checked(["ls-tree", "-r", "-z", "HEAD"], cwd))
        texts = {p: self._read_blob(cwd, blobs[p][1]) for p in conflicted_paths if p in blobs}
        clean_before: dict[str, bytes] = {}
        if clean_blobs is not None:
            for path, blob in blobs.items():
                if path in conflicted_paths or path not in clean_blobs or blob == clean_blobs[path]:
                    continue
                if blob[0] == clean_blobs[path][0] and blob[0] in _REGULAR_MODES and is_test_only_path(path):
                    texts[path] = self._read_blob(cwd, blob[1])
                    clean_before[path] = self._read_blob(cwd, clean_blobs[path][1])
        untracked = tuple(p for p in self._checked(["ls-files", "--others", "--exclude-standard", "-z"], cwd).split("\0") if p)
        unmerged_raw = self._checked(["ls-files", "-u", "-z"], cwd)
        unmerged = tuple(sorted({e.split("\t", 1)[1] for e in unmerged_raw.split("\0") if e}))
        return ResolvedTreeState(head_oid, parents, blobs, texts, untracked, unmerged, clean_before)

    def commit_all(self, cwd: str, message: str) -> str | None:
        if not self._checked(["status", "--porcelain"], cwd).strip():
            return None
        self._checked(["add", "-A"], cwd)
        self._checked(["commit", "-m", message], cwd)
        return self._checked(["rev-parse", "HEAD"], cwd).strip()

    def abort_merge(self, cwd: str) -> None:
        if self._has_merge_head(cwd):
            self._checked(["merge", "--abort"], cwd)

    def push_branch(self, cwd: str, branch: str) -> None:
        self._checked(["push", "origin", f"HEAD:refs/heads/{branch}"], cwd)
