"""Pure deterministic diff3 parser and trivial-merge verifier for PR shepherding.

User docs:
    Parse 15-char diff3 conflict output via `parse_diff3(text)`, verify a
    resolved merge tree against a `MergeSnapshot` via
    `verify_trivial_merge(snapshot, resolved_blobs, resolved_texts)`, and read
    an offline agent's structured verdict via `parse_agent_verdict(path)`.

Maintainer docs:
    Pure stdlib leaf module (zero git, subprocess, or network I/O) sitting at
    the bottom of the `issue_agent` DAG. Enforces a fail-closed gate: a merge
    resolution is `trivial` iff there are zero structural conflicts, every
    non-conflicted file blob matches the pre-resolution index verbatim, every
    clean segment inside each conflicted file is preserved verbatim, and every
    conflict hunk strictly keeps both sides' changes (reordered/interleaved
    line insertions, disjoint single-sided edits, deduplicated identical edits,
    or disjoint single-line token merges with identical indentation).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path

DEFAULT_MARKER_SIZE = 15
_REGULAR_MODES: frozenset[str] = frozenset({"100644", "100755"})
_CONFLICT_MARKER_RE = re.compile(r"^(?:<{7,}|>{7,})(?: |$)|^={7,}$")
_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\d+(?:\.\d+)?'
    r"|->|==|!=|<=|>=|:=|\*\*|//|[+\-*/%&|^]=|\S"
)

_SharedInsertCheck = Callable[[tuple[str, ...], tuple[str, ...], tuple[str, ...]], bool]
_SingleConflictCheck = Callable[[str, str, str, str], bool]
_SpanMap = Mapping[int, tuple[int, tuple[str, ...]]]
_InsertMap = Mapping[int, tuple[str, ...]]


class Verdict(Enum):
    TRIVIAL = "trivial"
    SIGNIFICANT = "significant"


@dataclass(frozen=True)
class AgentVerdict:
    verdict: Verdict
    summary: str


@dataclass(frozen=True)
class ConflictHunk:
    base: tuple[str, ...]
    ours: tuple[str, ...]
    theirs: tuple[str, ...]


@dataclass(frozen=True)
class Diff3File:
    clean_segments: tuple[tuple[str, ...], ...]
    hunks: tuple[ConflictHunk, ...]

    def __post_init__(self) -> None:
        if len(self.clean_segments) != len(self.hunks) + 1:
            raise ValueError("clean_segments must have exactly len(hunks) + 1 entries")


@dataclass(frozen=True)
class StructuralConflict:
    path: str
    reason: str


@dataclass(frozen=True)
class MergeSnapshot:
    ours_sha: str
    theirs_sha: str
    base_sha: str
    clean_blobs: Mapping[str, tuple[str, str]]
    conflicted_paths: frozenset[str]
    structural_conflicts: tuple[StructuralConflict, ...]
    diff3_files: Mapping[str, Diff3File]
    conflicted_modes: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrivialCheckResult:
    is_trivial: bool
    reasons: tuple[str, ...]


def has_conflict_markers(text: str) -> bool:
    """Return True if any line looks like a 7+ char git conflict marker."""
    return any(_CONFLICT_MARKER_RE.match(line.rstrip("\r\n")) for line in text.splitlines())


def _is_marker(line: str, char: str, size: int) -> bool:
    prefix = char * size
    stripped = line.rstrip("\r\n")
    return stripped == prefix or stripped.startswith(prefix + " ")


def parse_diff3(text: str, marker_size: int = DEFAULT_MARKER_SIZE) -> Diff3File | None:
    """Parse `git merge-file --diff3` output; return None on malformed markers."""
    state = "clean"
    segments: list[tuple[str, ...]] = []
    hunks: list[ConflictHunk] = []
    buf: dict[str, list[str]] = {"clean": [], "ours": [], "base": [], "theirs": []}
    for line in text.splitlines(keepends=True):
        next_state = _step_diff3(state, line, marker_size, segments, hunks, buf)
        if next_state is None:
            return None
        state = next_state
    if state != "clean":
        return None
    segments.append(tuple(buf["clean"]))
    return Diff3File(tuple(segments), tuple(hunks))


def _step_diff3(
    state: str, line: str, size: int,
    segments: list[tuple[str, ...]], hunks: list[ConflictHunk], buf: dict[str, list[str]],
) -> str | None:
    if _is_marker(line, "<", size):
        if state != "clean":
            return None
        segments.append(tuple(buf["clean"]))
        buf["clean"] = []
        return "ours"
    if _is_marker(line, "|", size):
        return "base" if state == "ours" else None
    if _is_marker(line, "=", size):
        return "theirs" if state == "base" else None
    if _is_marker(line, ">", size):
        if state != "theirs":
            return None
        hunks.append(ConflictHunk(tuple(buf["base"]), tuple(buf["ours"]), tuple(buf["theirs"])))
        buf["ours"], buf["base"], buf["theirs"] = [], [], []
        return "clean"
    buf[state].append(line)
    return state


