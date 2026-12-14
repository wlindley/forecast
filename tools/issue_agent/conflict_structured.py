from __future__ import annotations

import ast
import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from issue_agent.conflict_edit_walk import (
    interleave_blocks_with_dedup,
    walk_3way_edits,
)

_PY_COMMENT_RE = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(#[^\r\n]*)')
_MD_DISALLOWED_RE = re.compile(r"^\s*(?:```|~~~)|</?[A-Za-z][^>]*>|\|")

ImportBinding = tuple[str, int, str | None, str, str | None]


def _extract_python_imports(lines: Sequence[str]) -> tuple[frozenset[ImportBinding], list[str]] | None:
    text = "".join(lines)
    if not text.strip():
        return frozenset(), []
    for line in lines:
        for match in _PY_COMMENT_RE.finditer(line):
            if match.group(2) is not None:
                return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    bindings: set[ImportBinding] = set()
    local_names: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bindings.add(("import", 0, None, alias.name, alias.asname))
                local_names.append(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                bindings.add(("from", stmt.level, stmt.module, alias.name, alias.asname))
                local_names.append(alias.asname or alias.name)
        else:
            return None
    return frozenset(bindings), local_names


def _has_alias_conflict(
    added_o: frozenset[ImportBinding],
    added_t: frozenset[ImportBinding],
) -> bool:
    o_targets = {(k, lvl, mod, name): asname for k, lvl, mod, name, asname in added_o}
    for k, lvl, mod, name, asname in added_t:
        target = (k, lvl, mod, name)
        if target in o_targets and o_targets[target] != asname:
            return True
    return False


def is_trivial_python_import_hunk(
    base: tuple[str, ...],
    ours: tuple[str, ...],
    theirs: tuple[str, ...],
    resolved: tuple[str, ...],
) -> bool:
    parsed = [_extract_python_imports(side) for side in (base, ours, theirs, resolved)]
    if any(item is None for item in parsed):
        return False
    assert parsed[0] is not None and parsed[1] is not None and parsed[2] is not None and parsed[3] is not None
    b_set, o_set, t_set, (r_set, r_locals) = parsed[0][0], parsed[1][0], parsed[2][0], parsed[3]
    if len(r_locals) != len(set(r_locals)):
        return False
    add_o, rem_o = o_set - b_set, b_set - o_set
    add_t, rem_t = t_set - b_set, b_set - t_set
    if _has_alias_conflict(add_o, add_t):
        return False
    expected = (b_set - rem_o - rem_t) | add_o | add_t
    return r_set == expected


def _json_shared_array_insert(o_ins: tuple[str, ...], t_ins: tuple[str, ...], chunk: tuple[str, ...]) -> bool:
    if interleave_blocks_with_dedup(tuple((x,) for x in o_ins), tuple((x,) for x in t_ins), tuple((x,) for x in chunk)):
        return True
    co, ct, cc = Counter(o_ins), Counter(t_ins), Counter(chunk)
    if list(chunk) == sorted(chunk) and all(max(co[k], ct[k]) <= cc[k] <= co[k] + ct[k] for k in set(co) | set(ct) | set(cc)):
        return True
    return False


def _json_canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _json_eq(left: Any, right: Any) -> bool:
    return _json_canon(left) == _json_canon(right)


def _encode_json_list(items: list[Any]) -> tuple[str, ...]:
    return tuple(_json_canon(x) for x in items)


def _verify_json_new_key(
    key: str, o: dict[str, Any], t: dict[str, Any], r: dict[str, Any]
) -> bool:
    in_o, in_t, in_r = key in o, key in t, key in r
    if in_o and not in_t:
        return in_r and _json_eq(r[key], o[key])
    if in_t and not in_o:
        return in_r and _json_eq(r[key], t[key])
    if in_o and in_t:
        return in_r and _json_eq(o[key], t[key]) and _json_eq(r[key], o[key])
    return not in_r


def _verify_json_dict(b: dict[str, Any], o: dict[str, Any], t: dict[str, Any], r: dict[str, Any]) -> bool:
    for key in set(b) | set(o) | set(t) | set(r):
        if key not in b:
            if not _verify_json_new_key(key, o, t, r):
                return False
            continue
        in_o, in_t, in_r = key in o, key in t, key in r
        if not in_o and not in_t:
            if in_r:
                return False
        elif not in_o:
            if not _json_eq(t[key], b[key]) or in_r:
                return False
        elif not in_t:
            if not _json_eq(o[key], b[key]) or in_r:
                return False
        elif not in_r or not _verify_json_value(b[key], o[key], t[key], r[key]):
            return False
    return True


def _verify_json_value(b: Any, o: Any, t: Any, r: Any) -> bool:
    if _json_eq(o, t):
        return _json_eq(r, o)
    if _json_eq(o, b):
        return _json_eq(r, t)
    if _json_eq(t, b):
        return _json_eq(r, o)
    if isinstance(b, dict) and isinstance(o, dict) and isinstance(t, dict) and isinstance(r, dict):
        return _verify_json_dict(b, o, t, r)
    if isinstance(b, list) and isinstance(o, list) and isinstance(t, list) and isinstance(r, list):
        return walk_3way_edits(
            _encode_json_list(b), _encode_json_list(o), _encode_json_list(t), _encode_json_list(r),
            _json_shared_array_insert,
        )
    return False


def is_trivial_json_merge(base_text: str, ours_text: str, theirs_text: str, resolved_text: str) -> bool:
    try:
        b, o, t, r = (json.loads(s) for s in (base_text, ours_text, theirs_text, resolved_text))
    except ValueError:
        return False
    return _verify_json_value(b, o, t, r)


def _split_trailing_punct(word: str) -> list[str]:
    core = word.rstrip(".,;:!?")
    if not core or len(core) == len(word):
        return [word]
    return [core, word[len(core) :]]


def _tokenize_markdown_words(lines: Sequence[str]) -> tuple[str, ...] | None:
    words: list[str] = []
    for line in lines:
        if _MD_DISALLOWED_RE.search(line):
            return None
        stripped = line.strip()
        if stripped.startswith("#"):
            words.append("\n#")
        for token in stripped.split():
            words.extend(_split_trailing_punct(token))
    return tuple(words)


def _word_shared_insert(o_ins: tuple[str, ...], t_ins: tuple[str, ...], chunk: tuple[str, ...]) -> bool:
    if chunk in (o_ins + t_ins, t_ins + o_ins):
        return True
    return o_ins == t_ins and chunk == o_ins


def is_trivial_markdown_hunk(
    base: tuple[str, ...],
    ours: tuple[str, ...],
    theirs: tuple[str, ...],
    resolved: tuple[str, ...],
) -> bool:
    b_w = _tokenize_markdown_words(base)
    o_w = _tokenize_markdown_words(ours)
    t_w = _tokenize_markdown_words(theirs)
    r_w = _tokenize_markdown_words(resolved)
    if b_w is None or o_w is None or t_w is None or r_w is None:
        return False
    return walk_3way_edits(b_w, o_w, t_w, r_w, _word_shared_insert)
