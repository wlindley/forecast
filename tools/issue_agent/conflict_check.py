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


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _tokenize_line(line: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(line.rstrip("\r\n")))


def _index_edits(base: Sequence[str], side: Sequence[str]) -> tuple[_InsertMap, _SpanMap]:
    inserts: dict[int, tuple[str, ...]] = {}
    spans: dict[int, tuple[int, tuple[str, ...]]] = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, base, side, autojunk=False).get_opcodes():
        if tag == "insert":
            inserts[i1] = tuple(side[j1:j2])
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for off in range(i2 - i1):
                spans[i1 + off] = (i1 + off + 1, (side[j1 + off],))
        elif tag in ("replace", "delete"):
            spans[i1] = (i2, tuple(side[j1:j2]))
    return inserts, spans


def _has_interior_touch(start: int, end: int, inserts: _InsertMap, spans: _SpanMap) -> bool:
    return any(start < idx < end for idx in inserts) or any(s < end and e > start for s, (e, _) in spans.items())


def _match_insert(
    o_ins: tuple[str, ...] | None, t_ins: tuple[str, ...] | None,
    resolved: tuple[str, ...], pos: int, shared_ok: _SharedInsertCheck,
) -> int | None:
    if o_ins is not None and t_ins is not None:
        total = len(o_ins) + len(t_ins)
        chunk = resolved[pos : pos + total]
        return pos + total if len(chunk) == total and shared_ok(o_ins, t_ins, chunk) else None
    ins = o_ins if o_ins is not None else t_ins
    if ins is None:
        return pos
    return pos + len(ins) if resolved[pos : pos + len(ins)] == ins else None


def _consume_span(
    i: int, base: tuple[str, ...], o_ins: _InsertMap, o_spans: _SpanMap,
    t_ins: _InsertMap, t_spans: _SpanMap, resolved: tuple[str, ...], pos: int,
    single_ok: _SingleConflictCheck | None,
) -> tuple[int, int] | None:
    o_sp, t_sp = o_spans.get(i), t_spans.get(i)
    if o_sp is None and t_sp is None:
        return (i + 1, pos + 1) if pos < len(resolved) and resolved[pos] == base[i] else None
    if o_sp is not None and t_sp is not None:
        if o_sp == t_sp:
            end, repl = o_sp
            return (end, pos + len(repl)) if resolved[pos : pos + len(repl)] == repl else None
        if single_ok and o_sp[0] == i + 1 and t_sp[0] == i + 1 and len(o_sp[1]) == 1 and len(t_sp[1]) == 1:
            if pos < len(resolved) and single_ok(base[i], o_sp[1][0], t_sp[1][0], resolved[pos]):
                return (i + 1, pos + 1)
        return None
    single = o_sp if o_sp is not None else t_sp
    assert single is not None
    end, repl = single
    other_ins, other_spans = (t_ins, t_spans) if o_sp is not None else (o_ins, o_spans)
    if _has_interior_touch(i, end, other_ins, other_spans):
        return None
    return (end, pos + len(repl)) if resolved[pos : pos + len(repl)] == repl else None


def _walk_3way_edits(
    base: tuple[str, ...], ours: tuple[str, ...], theirs: tuple[str, ...], resolved: tuple[str, ...],
    shared_ok: _SharedInsertCheck, single_ok: _SingleConflictCheck | None = None,
) -> bool:
    o_ins, o_spans = _index_edits(base, ours)
    t_ins, t_spans = _index_edits(base, theirs)
    i, pos, n = 0, 0, len(base)
    while i <= n:
        next_pos = _match_insert(o_ins.get(i), t_ins.get(i), resolved, pos, shared_ok)
        if next_pos is None:
            return False
        pos = next_pos
        if i == n:
            break
        step = _consume_span(i, base, o_ins, o_spans, t_ins, t_spans, resolved, pos, single_ok)
        if step is None:
            return False
        i, pos = step
    return pos == len(resolved)


def _token_shared_insert(o_ins: tuple[str, ...], t_ins: tuple[str, ...], chunk: tuple[str, ...]) -> bool:
    return chunk == o_ins + t_ins or chunk == t_ins + o_ins


def _line_shared_insert(o_ins: tuple[str, ...], t_ins: tuple[str, ...], chunk: tuple[str, ...]) -> bool:
    return Counter(chunk) == Counter(o_ins + t_ins)


def is_trivial_single_line_merge(base: str, ours: str, theirs: str, resolved: str) -> bool:
    """Return True iff `resolved` merges disjoint token edits with matching indent."""
    if not (_leading_ws(ours) == _leading_ws(theirs) == _leading_ws(resolved)):
        return False
    return _walk_3way_edits(
        _tokenize_line(base), _tokenize_line(ours), _tokenize_line(theirs), _tokenize_line(resolved),
        _token_shared_insert,
    )


def is_trivial_hunk(
    base: tuple[str, ...], ours: tuple[str, ...], theirs: tuple[str, ...], resolved: tuple[str, ...],
) -> bool:
    """Return True iff `resolved` keeps both sides' changes without extra edits."""
    return _walk_3way_edits(base, ours, theirs, resolved, _line_shared_insert, is_trivial_single_line_merge)


def _verify_file_hunks(diff3: Diff3File, resolved_lines: tuple[str, ...]) -> bool:
    first, last = diff3.clean_segments[0], diff3.clean_segments[-1]
    if resolved_lines[: len(first)] != first:
        return False
    end_limit = len(resolved_lines) - len(last)
    if end_limit < len(first) or resolved_lines[end_limit:] != last:
        return False
    return _align_hunk(diff3, resolved_lines, 0, len(first), end_limit, {})


def _align_hunk(
    diff3: Diff3File, resolved: tuple[str, ...], hunk_idx: int, pos: int, end_limit: int,
    memo: dict[tuple[int, int], bool],
) -> bool:
    if hunk_idx == len(diff3.hunks):
        return pos == end_limit
    key = (hunk_idx, pos)
    if key in memo:
        return memo[key]
    hunk = diff3.hunks[hunk_idx]
    if hunk_idx == len(diff3.hunks) - 1:
        ok = is_trivial_hunk(hunk.base, hunk.ours, hunk.theirs, resolved[pos:end_limit])
    else:
        ok = _match_next_segment(diff3, resolved, hunk_idx, pos, end_limit, memo)
    memo[key] = ok
    return ok


def _match_next_segment(
    diff3: Diff3File, resolved: tuple[str, ...], hunk_idx: int, pos: int, end_limit: int,
    memo: dict[tuple[int, int], bool],
) -> bool:
    hunk, seg = diff3.hunks[hunk_idx], diff3.clean_segments[hunk_idx + 1]
    seg_len = len(seg)
    for cand in range(pos, end_limit - seg_len + 1):
        if resolved[cand : cand + seg_len] != seg:
            continue
        if is_trivial_hunk(hunk.base, hunk.ours, hunk.theirs, resolved[pos:cand]):
            if _align_hunk(diff3, resolved, hunk_idx + 1, cand + seg_len, end_limit, memo):
                return True
    return False


def _check_tree_invariance(
    snapshot: MergeSnapshot, resolved_blobs: Mapping[str, tuple[str, str]]
) -> list[str]:
    reasons: list[str] = []
    expected = set(snapshot.clean_blobs)
    actual = {p for p in resolved_blobs if p not in snapshot.conflicted_paths}
    if added := sorted(actual - expected):
        reasons.append(f"added files outside conflict: {', '.join(added)}")
    if deleted := sorted(expected - actual):
        reasons.append(f"deleted files outside conflict: {', '.join(deleted)}")
    if modified := sorted(p for p in (expected & actual) if resolved_blobs[p] != snapshot.clean_blobs[p]):
        reasons.append(f"modified non-conflicted files: {', '.join(modified)}")
    return reasons


def _check_conflicted_file(
    path: str, snapshot: MergeSnapshot,
    resolved_blobs: Mapping[str, tuple[str, str]], resolved_texts: Mapping[str, bytes],
) -> str | None:
    blob = resolved_blobs.get(path)
    if blob is None:
        return f"conflicted file deleted: {path}"
    expected_mode = snapshot.conflicted_modes.get(path)
    if blob[0] not in _REGULAR_MODES or (expected_mode is not None and blob[0] != expected_mode):
        return f"mode changed on {path}: {blob[0]}"
    raw, diff3 = resolved_texts.get(path), snapshot.diff3_files.get(path)
    if raw is None or diff3 is None or b"\x00" in raw:
        return f"binary or unparseable conflict in {path}"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"non-UTF-8 content in {path}"
    if has_conflict_markers(text):
        return f"leftover conflict markers in {path}"
    if not _verify_file_hunks(diff3, tuple(text.splitlines(keepends=True))):
        return f"non-trivial edits in {path}"
    return None


def verify_trivial_merge(
    snapshot: MergeSnapshot,
    resolved_blobs: Mapping[str, tuple[str, str]],
    resolved_texts: Mapping[str, bytes],
) -> TrivialCheckResult:
    """Verify whether a resolved merge tree satisfies every trivial-merge rule."""
    reasons: list[str] = [f"structural conflict ({c.path}: {c.reason})" for c in snapshot.structural_conflicts]
    reasons.extend(_check_tree_invariance(snapshot, resolved_blobs))
    for path in sorted(snapshot.conflicted_paths):
        issue = _check_conflicted_file(path, snapshot, resolved_blobs, resolved_texts)
        if issue is not None:
            reasons.append(issue)
    return TrivialCheckResult(is_trivial=not reasons, reasons=tuple(reasons))


def parse_agent_verdict(path: Path) -> AgentVerdict:
    """Read and validate the agent's JSON verdict; fail closed to SIGNIFICANT."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return AgentVerdict(Verdict.SIGNIFICANT, "agent verdict missing or invalid JSON")
    if not isinstance(data, dict):
        return AgentVerdict(Verdict.SIGNIFICANT, "agent verdict must be a JSON object")
    raw_verdict, summary = data.get("verdict"), data.get("summary")
    if raw_verdict not in ("trivial", "significant"):
        return AgentVerdict(Verdict.SIGNIFICANT, "agent verdict value missing or unrecognized")
    if not isinstance(summary, str) or not summary.strip():
        return AgentVerdict(Verdict.SIGNIFICANT, "agent verdict summary missing or empty")
    return AgentVerdict(Verdict(raw_verdict), summary.strip())
