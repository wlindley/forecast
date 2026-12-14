from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

SharedInsertCheck = Callable[[tuple[str, ...], tuple[str, ...], tuple[str, ...]], bool]
SingleConflictCheck = Callable[[str, str, str, str], bool]
SpanMap = Mapping[int, tuple[int, tuple[str, ...]]]
InsertMap = Mapping[int, tuple[str, ...]]


def leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _index_edits(base: Sequence[str], side: Sequence[str]) -> tuple[InsertMap, SpanMap]:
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


def _has_interior_touch(start: int, end: int, inserts: InsertMap, spans: SpanMap) -> bool:
    return any(start < idx < end for idx in inserts) or any(s < end and e > start for s, (e, _) in spans.items())


@dataclass(frozen=True)
class _WalkCtx:
    base: tuple[str, ...]
    o_ins: InsertMap
    o_spans: SpanMap
    t_ins: InsertMap
    t_spans: SpanMap
    resolved: tuple[str, ...]
    shared_ok: SharedInsertCheck
    single_ok: SingleConflictCheck | None
    max_extra: int


def _consume_span(ctx: _WalkCtx, i: int, pos: int) -> tuple[int, int] | None:
    o_sp, t_sp = ctx.o_spans.get(i), ctx.t_spans.get(i)
    if o_sp is None and t_sp is None:
        return (i + 1, pos + 1) if pos < len(ctx.resolved) and ctx.resolved[pos] == ctx.base[i] else None
    if o_sp is not None and t_sp is not None:
        if o_sp == t_sp:
            end, repl = o_sp
            return (end, pos + len(repl)) if ctx.resolved[pos : pos + len(repl)] == repl else None
        if ctx.single_ok and o_sp[0] == i + 1 and t_sp[0] == i + 1 and len(o_sp[1]) == 1 and len(t_sp[1]) == 1:
            if pos < len(ctx.resolved) and ctx.single_ok(ctx.base[i], o_sp[1][0], t_sp[1][0], ctx.resolved[pos]):
                return (i + 1, pos + 1)
        return None
    single = o_sp if o_sp is not None else t_sp
    assert single is not None
    end, repl = single
    other_ins, other_spans = (ctx.t_ins, ctx.t_spans) if o_sp is not None else (ctx.o_ins, ctx.o_spans)
    if _has_interior_touch(i, end, other_ins, other_spans):
        return None
    return (end, pos + len(repl)) if ctx.resolved[pos : pos + len(repl)] == repl else None


def _candidate_insert_ends(ctx: _WalkCtx, i: int, pos: int) -> list[int]:
    o_item, t_item = ctx.o_ins.get(i), ctx.t_ins.get(i)
    if o_item is not None and t_item is not None:
        limit = min(len(ctx.resolved), pos + len(o_item) + len(t_item) + ctx.max_extra)
        return [end for end in range(pos, limit + 1) if ctx.shared_ok(o_item, t_item, ctx.resolved[pos:end])]
    ins = o_item if o_item is not None else t_item
    if ins is None:
        return [pos]
    return [pos + len(ins)] if ctx.resolved[pos : pos + len(ins)] == ins else []


def _walk_dp(ctx: _WalkCtx, i: int, pos: int, memo: dict[tuple[int, int], bool]) -> bool:
    key = (i, pos)
    if key in memo:
        return memo[key]
    for after_ins in _candidate_insert_ends(ctx, i, pos):
        if i == len(ctx.base):
            if after_ins == len(ctx.resolved):
                memo[key] = True
                return True
            continue
        step = _consume_span(ctx, i, after_ins)
        if step is not None and _walk_dp(ctx, step[0], step[1], memo):
            memo[key] = True
            return True
    memo[key] = False
    return False


def walk_3way_edits(
    base: tuple[str, ...],
    ours: tuple[str, ...],
    theirs: tuple[str, ...],
    resolved: tuple[str, ...],
    shared_ok: SharedInsertCheck,
    single_ok: SingleConflictCheck | None = None,
    *,
    max_shared_extra: int = 0,
) -> bool:
    o_ins, o_spans = _index_edits(base, ours)
    t_ins, t_spans = _index_edits(base, theirs)
    ctx = _WalkCtx(base, o_ins, o_spans, t_ins, t_spans, resolved, shared_ok, single_ok, max_shared_extra)
    return _walk_dp(ctx, 0, 0, {})


def interleave_blocks_with_dedup(
    o_blocks: tuple[tuple[str, ...], ...],
    t_blocks: tuple[tuple[str, ...], ...],
    c_blocks: tuple[tuple[str, ...], ...],
) -> bool:
    states: set[tuple[int, int]] = {(0, 0)}
    for blk in c_blocks:
        nxt: set[tuple[int, int]] = set()
        for a, b in states:
            match_a = a < len(o_blocks) and o_blocks[a] == blk
            match_b = b < len(t_blocks) and t_blocks[b] == blk
            if match_a:
                nxt.add((a + 1, b))
            if match_b:
                nxt.add((a, b + 1))
            if match_a and match_b:
                nxt.add((a + 1, b + 1))
        states = nxt
        if not states:
            return False
    return (len(o_blocks), len(t_blocks)) in states
