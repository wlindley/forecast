"""Pure commit-size hygiene, SLOC, and Tornhill hotspot calculators.

User docs:
    Call `compute_commit_hygiene(history, now_utc)` for rolling 7-day commit
    size stats and `compute_hotspots(repo_dir, history, now_utc, ...)` for
    Top-15 recency-weighted behavioral hotspots joined with branch coverage.

Maintainer docs:
    Depends on `status_page.boundaries.git_history` and
    `status_page.code_quality_models`. Performs zero subprocess calls so all
    math (14-day half-life decay, mid-rank percentiles, rename normalization)
    is deterministic and unit-tested directly.
"""
from __future__ import annotations

import ast
import io
import math
import os
import re
import tokenize
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from status_page.boundaries.git_history import GitHistorySnapshot
from status_page.code_quality_models import (
    CommitHygieneSummary, HotspotEntry, HotspotsSummary, MutationModuleSummary,
)

_LOCKFILES: frozenset[str] = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "pipfile.lock", "cargo.lock",
})
_PROD_EXTS: frozenset[str] = frozenset({".py", ".ts", ".tsx", ".sh", ".css"})
_SKIP_DIRS: frozenset[str] = frozenset({"tests", "__pycache__", "node_modules", "dist", "build", ".git", "venv", "env"})
_TEST_SUFFIXES: tuple[str, ...] = (".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx", ".d.ts")
_BRACE_RENAME_RE = re.compile(r"\{[^{}]*=>\s*([^{}]*)\}")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NON_CODE_TOKENS: frozenset[int] = frozenset({
    tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER,
})


def normalize_git_path(raw_path: str) -> str:
    """Resolve git `--numstat` rename syntax (`a/{old => new}` or `a => b`) to new path."""
    path = raw_path.strip().strip('"')
    if "=>" in path:
        path = _BRACE_RENAME_RE.sub(r"\1", path) if ("{" in path and "}" in path) else path.split("=>", 1)[1].strip()
    return re.sub(r"/{2,}", "/", path.replace("\\", "/")).lstrip("/")


def _is_hygiene_excluded(rel_path: str) -> bool:
    low = rel_path.lower()
    return low.endswith((".md", ".lock")) or low.rsplit("/", 1)[-1] in _LOCKFILES


def _is_production_file(rel_path: str) -> bool:
    parts = rel_path.split("/")
    if any(p.startswith(".") or p in _SKIP_DIRS for p in parts[:-1]):
        return False
    name = parts[-1]
    return not name.startswith("test_") and not name.endswith(_TEST_SUFFIXES) and Path(name).suffix.lower() in _PROD_EXTS


def _docstring_lines(source: str) -> set[int]:
    lines: set[int] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return lines
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def count_production_sloc(file_path: Path) -> int:
    """Count non-blank, non-comment (and non-docstring for `.py`) source lines."""
    text, ext = file_path.read_text(encoding="utf-8", errors="replace"), file_path.suffix.lower()
    if ext == ".py":
        doc_lines, code_lines = _docstring_lines(text), set()
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type not in _NON_CODE_TOKENS and tok.start[0] not in doc_lines:
                    code_lines.add(tok.start[0])
            return len(code_lines)
        except tokenize.TokenError:
            return sum(1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))
    if ext in {".ts", ".tsx", ".css"}:
        text = _BLOCK_COMMENT_RE.sub("", text)
    prefix = "#" if ext == ".sh" else "//"
    return sum(1 for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(prefix))


def _available_days(history: GitHistorySnapshot, now_utc: datetime) -> float:
    if history.oldest_commit_time is None:
        return 0.0
    return max(0.0, (now_utc - history.oldest_commit_time).total_seconds() / 86400.0)


def compute_commit_hygiene(
    history: GitHistorySnapshot, now_utc: datetime, *, window_days: int = 7, limit_loc: int = 200
) -> CommitHygieneSummary:
    """Compute rolling 7-day commit-size compliance (`<= limit_loc`, p90, max)."""
    avail_days, cutoff = _available_days(history, now_utc), now_utc - timedelta(days=window_days)
    sizes: list[int] = []
    for commit in history.commits_90d:
        if commit.commit_time >= cutoff:
            eligible = [f for f in commit.files if not f.is_binary and not _is_hygiene_excluded(normalize_git_path(f.path))]
            if eligible:
                sizes.append(sum(f.added + f.deleted for f in eligible))
    if not sizes:
        return CommitHygieneSummary(window_days, avail_days, history.is_shallow, 0, 0, None, limit_loc, None, None)
    sizes.sort()
    under = sum(1 for s in sizes if s <= limit_loc)
    return CommitHygieneSummary(
        window_days, avail_days, history.is_shallow, len(sizes), under,
        round((under / len(sizes)) * 100.0, 1), limit_loc, sizes[max(0, math.ceil(0.9 * len(sizes)) - 1)], sizes[-1],
    )


def _discover_production_sloc(repo_dir: Path) -> dict[str, int]:
    root, sloc_by_path = repo_dir.resolve(), {}
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS)
        cur = Path(current)
        for name in sorted(filenames):
            rel = (cur / name).relative_to(root).as_posix()
            if _is_production_file(rel):
                sloc = count_production_sloc(cur / name)
                if sloc > 0:
                    sloc_by_path[rel] = sloc
    return sloc_by_path


def _resolve_package(rel_path: str, package_roots: Sequence[tuple[str, str]]) -> str:
    for pkg, root in package_roots:
        if rel_path == root or rel_path.startswith(root + "/"):
            return pkg
    return rel_path.split("/", 1)[0] if "/" in rel_path else "root"


def _mid_rank_percentiles(values: Sequence[float]) -> list[float]:
    n = len(values)
    return [(sum(1 for x in values if x < v) + 0.5 * sum(1 for x in values if x == v)) / n for v in values] if n else []


def _accumulate_churn(
    history: GitHistorySnapshot, now_utc: datetime, sloc_map: Mapping[str, int], max_window_days: int, half_life_days: int
) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, int]]:
    revs, w_revs = {p: 0 for p in sloc_map}, {p: 0.0 for p in sloc_map}
    added, deleted = {p: 0 for p in sloc_map}, {p: 0 for p in sloc_map}
    for commit in history.commits_90d:
        age = max(0.0, (now_utc - commit.commit_time).total_seconds() / 86400.0)
        if age > max_window_days:
            continue
        weight, touched = 2.0 ** (-age / half_life_days), set()
        for f in commit.files:
            path = normalize_git_path(f.path)
            if path not in sloc_map:
                continue
            added[path] += f.added
            deleted[path] += f.deleted
            if path not in touched:
                touched.add(path)
                revs[path] += 1
                w_revs[path] += weight
    return revs, w_revs, added, deleted


def _is_weakly_tested(rank: float, cov: float | None, mut_score: float | None) -> bool:
    return rank >= 0.5 and ((cov is not None and cov < 80.0) or (mut_score is not None and mut_score < 70.0))


def compute_hotspots(
    repo_dir: Path, history: GitHistorySnapshot, now_utc: datetime,
    *, package_roots: Sequence[tuple[str, str]], coverage_by_path: Mapping[str, float],
    mutation_by_path: Mapping[str, MutationModuleSummary] | None = None,
    max_window_days: int = 90, half_life_days: int = 14, limit: int = 15,
) -> HotspotsSummary:
    """Compute Top-15 Tornhill behavioral hotspots joined with coverage and mutation scores."""
    sloc_map = _discover_production_sloc(repo_dir)
    revs, w_revs, added, deleted = _accumulate_churn(history, now_utc, sloc_map, max_window_days, half_life_days)
    paths = sorted(sloc_map)
    rev_pcts = _mid_rank_percentiles([w_revs[p] for p in paths])
    sloc_pcts = _mid_rank_percentiles([float(sloc_map[p]) for p in paths])
    mut_map = mutation_by_path or {}
    entries: list[HotspotEntry] = []
    for path, r_pct, s_pct in zip(paths, rev_pcts, sloc_pcts):
        if revs[path] <= 0:
            continue
        rank, cov, mut = r_pct * s_pct, coverage_by_path.get(path), mut_map.get(path)
        mut_score = mut.mutation_score_pct if mut is not None else None
        entries.append(HotspotEntry(
            path, _resolve_package(path, package_roots), sloc_map[path], revs[path], w_revs[path],
            added[path], deleted[path], (added[path] + deleted[path]) / sloc_map[path],
            rank, cov, _is_weakly_tested(rank, cov, mut_score),
            mut_score, mut.survived if mut is not None else None, mut.evaluated_at if mut is not None else None,
        ))
    entries.sort(key=lambda e: (-e.hotspot_rank, -e.weighted_revisions, -e.sloc, e.path))
    return HotspotsSummary(
        min(float(max_window_days), _available_days(history, now_utc)), max_window_days, half_life_days,
        history.is_shallow, len(sloc_map), tuple(entries[:limit]),
    )
