from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from issue_agent.conflict_edit_walk import (
    interleave_blocks_with_dedup,
    leading_ws,
    walk_3way_edits,
)

_TOKEN_RE = re.compile(
    r'`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r"[A-Za-z_]\w*|\d+(?:\.\d+)?|"
    r"===|!==|=>|->|==|!=|<=|>=|:=|\*\*|//|[+\-*/%&|^]=|\S"
)
_PY_COMMENT_RE = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(#[^\r\n]*)')
_JS_COMMENT_RE = re.compile(r'(`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(//[^\r\n]*)')
_OPEN_TO_CLOSE: Mapping[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSE_CHARS: frozenset[str] = frozenset(_OPEN_TO_CLOSE.values())
_DECLARATIVE_PREFIXES: tuple[str, ...] = ("import ", "from ", "export ", "export{")
_CONTINUATION_PREFIXES: tuple[str, ...] = ("else:", "elif ", "except", "finally:", ")", "]", "}")


def _indent_width(line: str) -> int:
    return len(leading_ws(line).expandtabs(4))


def _bracket_delta(line: str) -> int:
    delta = 0
    for tok in _TOKEN_RE.findall(line.rstrip("\r\n")):
        if tok in _OPEN_TO_CLOSE:
            delta += 1
        elif tok in _CLOSE_CHARS:
            delta -= 1
    return delta


def _next_non_blank_indent(lines: Sequence[str], start: int) -> int | None:
    for idx in range(start, len(lines)):
        if lines[idx].strip():
            return _indent_width(lines[idx])
    return None


def _should_attach_to_block(line: str, base_indent: int, depth: int, current: list[str]) -> bool:
    if not current:
        return True
    if depth > 0 or _indent_width(line) > base_indent:
        return True
    stripped = line.lstrip()
    if stripped.startswith(_CONTINUATION_PREFIXES):
        return True
    last_nb = next((item.lstrip() for item in reversed(current) if item.strip()), "")
    return last_nb.startswith("@")


def _split_line_blocks(lines: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    non_blank = [line for line in lines if line.strip()]
    if not non_blank:
        return ()
    base_indent = min(_indent_width(line) for line in non_blank)
    blocks: list[tuple[str, ...]] = []
    current: list[str] = []
    depth = 0
    for idx, line in enumerate(lines):
        if not line.strip():
            nxt = _next_non_blank_indent(lines, idx + 1)
            if current and (depth > 0 or (nxt is not None and nxt > base_indent)):
                current.append(line)
            elif current and not next((item.lstrip() for item in reversed(current) if item.strip()), "").startswith("@"):
                blocks.append(tuple(current))
                current = []
            continue
        if not _should_attach_to_block(line, base_indent, depth, current):
            blocks.append(tuple(current))
            current = []
        current.append(line)
        depth = max(0, depth + _bracket_delta(line))
    if current:
        blocks.append(tuple(current))
    return tuple(blocks)


def _is_declarative_single_line(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith(_DECLARATIVE_PREFIXES):
        return True
    if stripped.endswith(","):
        return stripped[0] in ("'", '"', "[", "(", "{") or stripped[:-1].isidentifier()
    return False


def _is_sorted_single_line_declarations(
    o_blocks: tuple[tuple[str, ...], ...],
    t_blocks: tuple[tuple[str, ...], ...],
    c_blocks: tuple[tuple[str, ...], ...],
) -> bool:
    if any(len(b) != 1 for b in o_blocks + t_blocks + c_blocks):
        return False
    o_lines = [b[0] for b in o_blocks]
    t_lines = [b[0] for b in t_blocks]
    c_lines = [b[0] for b in c_blocks]
    if c_lines != sorted(c_lines) or not all(_is_declarative_single_line(line) for line in o_lines + t_lines):
        return False
    co, ct, cc = Counter(o_lines), Counter(t_lines), Counter(c_lines)
    for item in set(co) | set(ct) | set(cc):
        if not (max(co[item], ct[item]) <= cc[item] <= co[item] + ct[item]):
            return False
    return True


def is_valid_shared_line_insert(
    o_ins: tuple[str, ...],
    t_ins: tuple[str, ...],
    chunk: tuple[str, ...],
) -> bool:
    o_blocks = _split_line_blocks(o_ins)
    t_blocks = _split_line_blocks(t_ins)
    c_blocks = _split_line_blocks(chunk)
    in_blanks = sum(1 for line in o_ins if not line.strip()) + sum(1 for line in t_ins if not line.strip())
    out_blanks = sum(1 for line in chunk if not line.strip())
    has_multiline = any(len(b) > 1 for b in o_blocks + t_blocks)
    max_blanks = max(in_blanks, 2 if has_multiline else 0)
    if out_blanks > max_blanks:
        return False
    if interleave_blocks_with_dedup(o_blocks, t_blocks, c_blocks):
        return True
    return _is_sorted_single_line_declarations(o_blocks, t_blocks, c_blocks)


def _tokenize_line_with_comments(line: str, path: str) -> tuple[str, ...]:
    body = line.rstrip("\r\n")
    comment = ""
    if path.endswith(".py"):
        for match in _PY_COMMENT_RE.finditer(body):
            if match.group(2) is not None:
                comment = match.group(2).rstrip()
                body = body[: match.start(2)]
                break
    elif path.endswith((".ts", ".tsx", ".js", ".jsx")):
        for match in _JS_COMMENT_RE.finditer(body):
            if match.group(2) is not None:
                comment = match.group(2).rstrip()
                body = body[: match.start(2)]
                break
    tokens = _TOKEN_RE.findall(body)
    if comment:
        tokens.append(comment)
    return tuple(tokens)


def _should_drop_trailing_comma(close_tok: str, opener_info: tuple[str, bool, int]) -> bool:
    if close_tok in ("]", "}"):
        return True
    _, is_call_like, comma_count = opener_info
    return is_call_like or comma_count >= 2


def _tokenize_bracket_aware(lines: Sequence[str], path: str) -> tuple[str, ...] | None:
    out: list[str] = []
    stack: list[list[Any]] = []
    prev_tok = ""
    for line in lines:
        if '"""' in line or "'''" in line:
            return None
        toks = _tokenize_line_with_comments(line, path)
        if not toks:
            continue
        if not stack:
            out.append(f"\n@{leading_ws(line)}")
        for tok in toks:
            if tok in _OPEN_TO_CLOSE:
                call_like = prev_tok.isidentifier() or prev_tok in (")", "]", "import")
                stack.append([_OPEN_TO_CLOSE[tok], call_like, 0])
                out.append(tok)
            elif tok in _CLOSE_CHARS:
                if not stack or stack[-1][0] != tok:
                    return None
                info = stack.pop()
                if out and out[-1] == "," and _should_drop_trailing_comma(tok, (info[0], info[1], info[2])):
                    out.pop()
                out.append(tok)
            else:
                if tok == "," and stack:
                    stack[-1][2] += 1
                out.append(tok)
            prev_tok = tok
    return None if stack else tuple(out)


def _token_shared_insert(o_ins: tuple[str, ...], t_ins: tuple[str, ...], chunk: tuple[str, ...]) -> bool:
    if chunk in (o_ins + t_ins, t_ins + o_ins):
        return True
    if o_ins == t_ins and chunk == o_ins:
        return True
    if o_ins and t_ins and o_ins[0] != "," and o_ins[-1] != "," and t_ins[0] != "," and t_ins[-1] != ",":
        return chunk in (o_ins + (",",) + t_ins, t_ins + (",",) + o_ins)
    return False


def is_trivial_single_line_merge(base: str, ours: str, theirs: str, resolved: str, path: str = "") -> bool:
    if not (leading_ws(ours) == leading_ws(theirs) == leading_ws(resolved)):
        return False
    b_toks = _tokenize_line_with_comments(base, path)
    o_toks = _tokenize_line_with_comments(ours, path)
    t_toks = _tokenize_line_with_comments(theirs, path)
    r_toks = _tokenize_line_with_comments(resolved, path)
    return walk_3way_edits(b_toks, o_toks, t_toks, r_toks, _token_shared_insert, max_shared_extra=1)


def is_trivial_bracket_token_merge(
    base: tuple[str, ...],
    ours: tuple[str, ...],
    theirs: tuple[str, ...],
    resolved: tuple[str, ...],
    path: str = "",
) -> bool:
    b_toks = _tokenize_bracket_aware(base, path)
    o_toks = _tokenize_bracket_aware(ours, path)
    t_toks = _tokenize_bracket_aware(theirs, path)
    r_toks = _tokenize_bracket_aware(resolved, path)
    if b_toks is None or o_toks is None or t_toks is None or r_toks is None:
        return False
    return walk_3way_edits(b_toks, o_toks, t_toks, r_toks, _token_shared_insert, max_shared_extra=1)
