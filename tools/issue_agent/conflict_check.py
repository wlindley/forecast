from __future__ import annotations

import ast
import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from issue_agent.conflict_edit_walk import walk_3way_edits
from issue_agent.conflict_rules import (
    is_trivial_bracket_token_merge,
    is_trivial_single_line_merge,
    is_valid_shared_line_insert,
)
from issue_agent.conflict_structured import (
    is_trivial_json_merge,
    is_trivial_markdown_hunk,
    is_trivial_python_import_hunk,
)
from issue_agent.conflict_test_guard import (
    MAX_TEST_ADAPTATION_LINES,
    allowlist_has_additions,
    count_clean_test_adaptation_lines,
    count_conflicted_test_adaptation_lines,
    is_allowlist_path,
    is_red_line_path,
    is_test_only_path,
)

DEFAULT_MARKER_SIZE = 15
_REGULAR_MODES: frozenset[str] = frozenset({"100644", "100755"})
_CONFLICT_MARKER_RE = re.compile(r"^(?:<{7,}|>{7,})(?: |$)|^={7,}$")

__all__ = [
    "AgentVerdict",
    "ConflictHunk",
    "DEFAULT_MARKER_SIZE",
    "Diff3File",
    "MergeSnapshot",
    "StructuralConflict",
    "TrivialCheckResult",
    "Verdict",
    "has_conflict_markers",
    "is_trivial_hunk",
    "is_trivial_single_line_merge",
    "parse_agent_verdict",
    "parse_diff3",
    "verify_trivial_merge",
]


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

    def reconstruct_side(self, side: str) -> str:
        parts: list[str] = []
        for idx, hunk in enumerate(self.hunks):
            parts.extend(self.clean_segments[idx])
            parts.extend(getattr(hunk, side))
        parts.extend(self.clean_segments[-1])
        return "".join(parts)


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
    identical_add_blobs: Mapping[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class TrivialCheckResult:
    is_trivial: bool
    reasons: tuple[str, ...]


def has_conflict_markers(text: str) -> bool:
    return any(_CONFLICT_MARKER_RE.match(line.rstrip("\r\n")) for line in text.splitlines())


def _is_marker(line: str, char: str, size: int) -> bool:
    prefix = char * size
    stripped = line.rstrip("\r\n")
    return stripped == prefix or stripped.startswith(prefix + " ")


def parse_diff3(text: str, marker_size: int = DEFAULT_MARKER_SIZE) -> Diff3File | None:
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
    state: str,
    line: str,
    size: int,
    segments: list[tuple[str, ...]],
    hunks: list[ConflictHunk],
    buf: dict[str, list[str]],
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


def is_trivial_hunk(
    base: tuple[str, ...],
    ours: tuple[str, ...],
    theirs: tuple[str, ...],
    resolved: tuple[str, ...],
    path: str = "",
) -> bool:
    single_check = functools.partial(is_trivial_single_line_merge, path=path)
    if walk_3way_edits(base, ours, theirs, resolved, is_valid_shared_line_insert, single_check, max_shared_extra=2):
        return True
    if is_trivial_bracket_token_merge(base, ours, theirs, resolved, path):
        return True
    if path.endswith(".py") and is_trivial_python_import_hunk(base, ours, theirs, resolved):
        return True
    if path.endswith(".md") and not is_red_line_path(path):
        return is_trivial_markdown_hunk(base, ours, theirs, resolved)
    return False


def _verify_file_hunks(diff3: Diff3File, resolved_lines: tuple[str, ...], path: str = "") -> bool:
    first, last = diff3.clean_segments[0], diff3.clean_segments[-1]
    if resolved_lines[: len(first)] != first:
        return False
    end_limit = len(resolved_lines) - len(last)
    if end_limit < len(first) or resolved_lines[end_limit:] != last:
        return False
    return _align_hunk(diff3, resolved_lines, 0, len(first), end_limit, path, {})


def _align_hunk(
    diff3: Diff3File,
    resolved: tuple[str, ...],
    hunk_idx: int,
    pos: int,
    end_limit: int,
    path: str,
    memo: dict[tuple[int, int], bool],
) -> bool:
    if hunk_idx == len(diff3.hunks):
        return pos == end_limit
    key = (hunk_idx, pos)
    if key in memo:
        return memo[key]
    hunk = diff3.hunks[hunk_idx]
    if hunk_idx == len(diff3.hunks) - 1:
        ok = is_trivial_hunk(hunk.base, hunk.ours, hunk.theirs, resolved[pos:end_limit], path)
    else:
        ok = _match_next_segment(diff3, resolved, hunk_idx, pos, end_limit, path, memo)
    memo[key] = ok
    return ok


def _match_next_segment(
    diff3: Diff3File,
    resolved: tuple[str, ...],
    hunk_idx: int,
    pos: int,
    end_limit: int,
    path: str,
    memo: dict[tuple[int, int], bool],
) -> bool:
    hunk, seg = diff3.hunks[hunk_idx], diff3.clean_segments[hunk_idx + 1]
    seg_len = len(seg)
    for cand in range(pos, end_limit - seg_len + 1):
        if resolved[cand : cand + seg_len] != seg:
            continue
        if is_trivial_hunk(hunk.base, hunk.ours, hunk.theirs, resolved[pos:cand], path):
            if _align_hunk(diff3, resolved, hunk_idx + 1, cand + seg_len, end_limit, path, memo):
                return True
    return False


def _decode_clean_utf8(raw: bytes | None) -> str | None:
    if raw is None or b"\x00" in raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return None if has_conflict_markers(text) else text


def _classify_modified_clean_file(
    path: str,
    before_blob: tuple[str, str],
    after_blob: tuple[str, str],
    before_raw: bytes | None,
    after_raw: bytes | None,
) -> tuple[str, str | tuple[str, str, str]]:
    if is_red_line_path(path):
        return ("reason", f"hard red-line path touched: {path}")
    same_mode = after_blob[0] == before_blob[0] and after_blob[0] in _REGULAR_MODES
    before = _decode_clean_utf8(before_raw) if same_mode else None
    after = _decode_clean_utf8(after_raw) if same_mode else None
    if is_test_only_path(path) and before is not None and after is not None:
        return ("test", (path, before, after))
    return ("bad", path)


def _check_tree_invariance(
    snapshot: MergeSnapshot,
    resolved_blobs: Mapping[str, tuple[str, str]],
    resolved_texts: Mapping[str, bytes],
    clean_before_texts: Mapping[str, bytes],
) -> tuple[list[str], list[tuple[str, str, str]]]:
    reasons: list[str] = []
    clean_tests: list[tuple[str, str, str]] = []
    expected = set(snapshot.clean_blobs)
    actual = {p for p in resolved_blobs if p not in snapshot.conflicted_paths}
    if added := sorted(actual - expected):
        reasons.append(f"added files outside conflict: {', '.join(added)}")
    if deleted := sorted(expected - actual):
        reasons.append(f"deleted files outside conflict: {', '.join(deleted)}")
    bad_modified: list[str] = []
    for path in sorted(expected & actual):
        if resolved_blobs[path] == snapshot.clean_blobs[path]:
            continue
        kind, item = _classify_modified_clean_file(
            path, snapshot.clean_blobs[path], resolved_blobs[path], clean_before_texts.get(path), resolved_texts.get(path)
        )
        if kind == "reason" and isinstance(item, str):
            reasons.append(item)
        elif kind == "test" and isinstance(item, tuple):
            clean_tests.append(item)
        elif isinstance(item, str):
            bad_modified.append(item)
    if bad_modified:
        reasons.append(f"modified non-conflicted files: {', '.join(bad_modified)}")
    return reasons, clean_tests


def _check_identical_add(
    path: str,
    expected_blob: tuple[str, str],
    actual_blob: tuple[str, str],
    raw: bytes | None,
) -> str | None:
    if actual_blob != expected_blob:
        return f"identical add/add modified on {path}"
    if raw is not None and _decode_clean_utf8(raw) is None:
        return f"binary, non-UTF-8, or leftover conflict markers in {path}"
    return None


def _check_python_syntax(path: str, text: str) -> str | None:
    if not path.endswith(".py"):
        return None
    try:
        ast.parse(text)
    except SyntaxError:
        return f"invalid Python syntax in {path}"
    return None


def _decode_conflicted_text(
    path: str,
    raw: bytes | None,
    diff3: Diff3File | None,
) -> tuple[str | None, str | None]:
    if raw is None or diff3 is None or b"\x00" in raw:
        return None, f"binary or unparseable conflict in {path}"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, f"non-UTF-8 content in {path}"
    if has_conflict_markers(text):
        return None, f"leftover conflict markers in {path}"
    if is_allowlist_path(path) and allowlist_has_additions(diff3.reconstruct_side("theirs"), text):
        return None, f"allowlist.json entry addition requires owner review: {path}"
    if syntax_err := _check_python_syntax(path, text):
        return None, syntax_err
    return text, None


def _check_conflicted_file(
    path: str,
    snapshot: MergeSnapshot,
    resolved_blobs: Mapping[str, tuple[str, str]],
    resolved_texts: Mapping[str, bytes],
) -> tuple[str, str | None]:
    if is_red_line_path(path):
        return ("error", f"hard red-line path touched: {path}")
    blob = resolved_blobs.get(path)
    if blob is None:
        return ("error", f"conflicted file deleted: {path}")
    expected_mode = snapshot.conflicted_modes.get(path)
    if blob[0] not in _REGULAR_MODES or (expected_mode is not None and blob[0] != expected_mode):
        return ("error", f"mode changed on {path}: {blob[0]}")
    if path in snapshot.identical_add_blobs:
        err = _check_identical_add(path, snapshot.identical_add_blobs[path], blob, resolved_texts.get(path))
        return ("error", err) if err is not None else ("ok", None)
    diff3 = snapshot.diff3_files.get(path)
    text, err = _decode_conflicted_text(path, resolved_texts.get(path), diff3)
    if err is not None or text is None or diff3 is None:
        return ("error", err or f"binary or unparseable conflict in {path}")
    if _verify_file_hunks(diff3, tuple(text.splitlines(keepends=True)), path):
        return ("ok", None)
    if path.endswith(".json") and is_trivial_json_merge(
        diff3.reconstruct_side("base"), diff3.reconstruct_side("ours"), diff3.reconstruct_side("theirs"), text
    ):
        return ("ok", None)
    return ("test_candidate", text) if is_test_only_path(path) else ("error", f"non-trivial edits in {path}")


def _verify_test_adaptations(
    snapshot: MergeSnapshot,
    conflicted_tests: list[tuple[str, str]],
    clean_tests: list[tuple[str, str, str]],
) -> list[str]:
    reasons: list[str] = []
    total_lines = 0
    for path, text in conflicted_tests:
        diff3 = snapshot.diff3_files[path]
        count = count_conflicted_test_adaptation_lines(
            path, diff3.reconstruct_side("base"), diff3.reconstruct_side("ours"), diff3.reconstruct_side("theirs"), text
        )
        if count is None:
            reasons.append(f"non-trivial edits in {path}")
        else:
            total_lines += count
    for path, before, after in clean_tests:
        count = count_clean_test_adaptation_lines(path, before, after)
        if count is None:
            reasons.append(f"modified non-conflicted test file failed guard: {path}")
        else:
            total_lines += count
    if not reasons and total_lines > MAX_TEST_ADAPTATION_LINES:
        reasons.append(f"test adaptation exceeds {MAX_TEST_ADAPTATION_LINES}-line limit ({total_lines} lines)")
    return reasons


def verify_trivial_merge(
    snapshot: MergeSnapshot,
    resolved_blobs: Mapping[str, tuple[str, str]],
    resolved_texts: Mapping[str, bytes],
    *,
    clean_before_texts: Mapping[str, bytes] | None = None,
) -> TrivialCheckResult:
    reasons: list[str] = [f"structural conflict ({c.path}: {c.reason})" for c in snapshot.structural_conflicts]
    tree_reasons, clean_tests = _check_tree_invariance(
        snapshot, resolved_blobs, resolved_texts, clean_before_texts or {}
    )
    reasons.extend(tree_reasons)
    conflicted_tests: list[tuple[str, str]] = []
    for path in sorted(snapshot.conflicted_paths):
        kind, payload = _check_conflicted_file(path, snapshot, resolved_blobs, resolved_texts)
        if kind == "error" and payload is not None:
            reasons.append(payload)
        elif kind == "test_candidate" and payload is not None:
            conflicted_tests.append((path, payload))
    if conflicted_tests or clean_tests:
        if reasons:
            reasons.extend(f"non-trivial edits in {p}" for p, _ in conflicted_tests)
            reasons.extend(f"modified non-conflicted files: {p}" for p, _, _ in clean_tests)
        else:
            reasons.extend(_verify_test_adaptations(snapshot, conflicted_tests, clean_tests))
    return TrivialCheckResult(is_trivial=not reasons, reasons=tuple(reasons))


def parse_agent_verdict(path: Path) -> AgentVerdict:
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
