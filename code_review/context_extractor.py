"""Context extraction: eligible units, external callers, test matching, and content hashes.

User docs:
    Call `discover_review_units(repo, report, min_sloc=50)` to enumerate all
    eligible production Python modules (>50 SLOC) with deterministic AST caller
    excerpts, matched test files, stripped public API surfaces, and content hashes.

Maintainer docs:
    Depends on `code_review.ast_helpers`, `code_review.models`, `quality`
    (public facade), and `status_page` (public facade). Never exposes
    deterministic proxies in extracted prompt context.
"""
from __future__ import annotations

import ast
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from code_review.ast_helpers import (
    defined_public_symbols,
    extract_public_api_surface,
    imported_target_aliases,
    usage_windows,
)
from code_review.models import DEFAULT_MIN_MODULE_SLOC
from quality import DagEdge, DiscoveredFile, DiscoveredRepo, QualityReport
from status_page import count_production_sloc

_IGNORED_TEST_NAMES: frozenset[str] = frozenset({"__init__.py", "fakes.py", "test_typecheck.py", "test_conformance.py"})
_MAX_CALLER_SITES = 12
_MAX_CALLER_LINES = 160


@dataclass(frozen=True)
class CallerExcerpt:
    """One bounded, line-numbered excerpt of an external module calling the target."""

    path: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class ReviewUnitContext:
    """Immutable LLM-ready context and content hashes for one reviewable module."""

    file: DiscoveredFile
    sloc: int
    module_source: str
    caller_excerpts: tuple[CallerExcerpt, ...]
    callers_hash: str
    test_files: tuple[DiscoveredFile, ...]
    test_sources: Mapping[str, str]
    public_api_surface: str
    unit_hash: str
    allowed_sources_a: Mapping[str, str]
    allowed_sources_b: Mapping[str, str]


def _collect_caller_excerpts(
    caller: DiscoveredFile,
    target_mod: str,
    pkg_mod: str,
    public_syms: frozenset[str],
    remaining_sites: int,
    remaining_lines: int,
) -> tuple[list[CallerExcerpt], str | None, int]:
    src_text = caller.abs_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    aliases, imp_lines = imported_target_aliases(tree, target_mod, pkg_mod, public_syms)
    if not aliases:
        return [], None, 0
    lines = src_text.splitlines()
    found: list[CallerExcerpt] = []
    used = 0
    for start, end in usage_windows(tree, aliases, imp_lines, len(lines)):
        span = end - start + 1
        if len(found) >= remaining_sites or used + span > remaining_lines:
            break
        numbered = "\n".join(f"L{ln}: {lines[ln - 1]}" for ln in range(start, end + 1))
        found.append(CallerExcerpt(caller.rel_path, start, end, numbered))
        used += span
    return found, (src_text if found else None), used


def extract_caller_excerpts(
    target: DiscoveredFile,
    prod_files: Sequence[DiscoveredFile],
    edges: Sequence[DagEdge],
    *,
    max_sites: int = _MAX_CALLER_SITES,
    max_lines: int = _MAX_CALLER_LINES,
) -> tuple[tuple[CallerExcerpt, ...], str, dict[str, str]]:
    """Extract deterministic bounded AST excerpts of external callers importing `target`."""
    pkg_mod = target.module_name.split(".")[0]
    public_syms = defined_public_symbols(ast.parse(target.abs_path.read_text(encoding="utf-8"), filename=target.rel_path))
    by_mod = {f.module_name: f for f in prod_files}
    importers = sorted({
        e.source for e in edges
        if e.source != target.module_name and e.target in (target.module_name, pkg_mod) and e.source in by_mod
    })
    excerpts: list[CallerExcerpt] = []
    caller_sources: dict[str, str] = {}
    used_lines = 0
    for src_mod in importers:
        if len(excerpts) >= max_sites or used_lines >= max_lines:
            break
        found, src_text, used = _collect_caller_excerpts(
            by_mod[src_mod], target.module_name, pkg_mod, public_syms, max_sites - len(excerpts), max_lines - used_lines
        )
        excerpts.extend(found)
        if src_text is not None:
            caller_sources[by_mod[src_mod].rel_path] = src_text
        used_lines += used
    canonical = "\n---\n".join(f"{e.path}:{e.start_line}-{e.end_line}\n{e.text}" for e in excerpts)
    return tuple(excerpts), hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16], caller_sources


def match_test_files(target: DiscoveredFile, test_files: Sequence[DiscoveredFile]) -> tuple[DiscoveredFile, ...]:
    """Match test file(s) in `target.package` by stem first, then AST import fallback."""
    candidates = [
        t for t in test_files
        if t.package == target.package and Path(t.rel_path).name not in _IGNORED_TEST_NAMES
    ]
    stem = Path(target.rel_path).stem
    direct = [
        t for t in candidates
        if Path(t.rel_path).stem == f"test_{stem}" or Path(t.rel_path).stem.startswith(f"test_{stem}_")
    ]
    if direct:
        return tuple(sorted(direct, key=lambda f: f.rel_path))
    public_syms = defined_public_symbols(ast.parse(target.abs_path.read_text(encoding="utf-8"), filename=target.rel_path))
    pkg_mod = target.module_name.split(".")[0]
    matched = [
        t for t in candidates
        if imported_target_aliases(ast.parse(t.abs_path.read_text(encoding="utf-8")), target.module_name, pkg_mod, public_syms)[0]
    ]
    return tuple(sorted(matched, key=lambda f: f.rel_path))


def _compute_unit_hash(module_source: str, test_sources: Mapping[str, str]) -> str:
    h = hashlib.sha256(module_source.encode("utf-8"))
    for path in sorted(test_sources):
        h.update(b"\0")
        h.update(path.encode("utf-8"))
        h.update(b"\0")
        h.update(test_sources[path].encode("utf-8"))
    return h.hexdigest()[:16]


def discover_review_units(
    repo: DiscoveredRepo, report: QualityReport, *, min_sloc: int = DEFAULT_MIN_MODULE_SLOC
) -> tuple[ReviewUnitContext, ...]:
    """Discover all production Python modules > `min_sloc` with callers, tests, and hashes."""
    units: list[ReviewUnitContext] = []
    for item in sorted(repo.production_files, key=lambda f: f.rel_path):
        sloc = count_production_sloc(item.abs_path)
        if sloc <= min_sloc:
            continue
        src = item.abs_path.read_text(encoding="utf-8")
        excerpts, callers_hash, caller_srcs = extract_caller_excerpts(item, repo.production_files, report.dag.edges)
        tests = match_test_files(item, repo.test_files)
        test_srcs = {t.rel_path: t.abs_path.read_text(encoding="utf-8") for t in tests}
        units.append(ReviewUnitContext(
            file=item, sloc=sloc, module_source=src, caller_excerpts=excerpts, callers_hash=callers_hash,
            test_files=tests, test_sources=MappingProxyType(test_srcs),
            public_api_surface=extract_public_api_surface(src),
            unit_hash=_compute_unit_hash(src, test_srcs),
            allowed_sources_a=MappingProxyType({item.rel_path: src, **caller_srcs}),
            allowed_sources_b=MappingProxyType({item.rel_path: src, **test_srcs}),
        ))
    return tuple(units)
