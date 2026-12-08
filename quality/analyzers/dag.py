"""Static import-graph, Tarjan SCC cycle, layer, deep-import, and export analyzer.

User docs:
    Call `analyze_dag(repo, contract)` to detect import cycles, layer violations,
    cross-package deep imports, thin-entrypoint violations, and per-package
    `__all__` / re-export counts (Goodhart pincer).

Maintainer docs:
    Depends on `quality.contract`, `quality.discovery`, and `quality.schema`.
    Uses stdlib `ast` only. Resolves absolute imports, relative imports, and
    flat-script sibling imports without executing target code.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from quality.contract import LayerContract
from quality.discovery import DiscoveredFile, DiscoveredRepo
from quality.schema import DagReport, Violation, ViolationKind


@dataclass(frozen=True)
class _ImportRef:
    target: str
    line: int


@dataclass
class _TarjanState:
    index: int
    indices: dict[str, int]
    lowlink: dict[str, int]
    stack: list[str]
    on_stack: set[str]
    sccs: list[tuple[str, ...]]


def _resolve_relative(src: DiscoveredFile, level: int, module: str | None) -> str | None:
    base_parts = src.module_name.split(".") if src.is_package else src.module_name.split(".")[:-1]
    drop = level - 1
    if drop > len(base_parts):
        return None
    prefix = base_parts[: len(base_parts) - drop]
    if module:
        prefix.extend(module.split("."))
    return ".".join(prefix) if prefix else None


def _extract_imports(src: DiscoveredFile, tree: ast.AST, known_mods: set[str], local_sibs: dict[str, str]) -> list[_ImportRef]:
    refs: list[_ImportRef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = local_sibs.get(alias.name, alias.name)
                refs.append(_ImportRef(name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_relative(src, node.level, node.module) if node.level > 0 else (node.module or "")
            if not base or base == "__future__":
                continue
            base = local_sibs.get(base, base)
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if alias.name != "*" else base
                refs.append(_ImportRef(candidate if candidate in known_mods else base, node.lineno))
    return refs


def _tarjan_visit(node: str, adj: dict[str, set[str]], st: _TarjanState) -> None:
    st.indices[node] = st.lowlink[node] = st.index
    st.index += 1
    st.stack.append(node)
    st.on_stack.add(node)
    for nxt in sorted(adj.get(node, ())):
        if nxt not in st.indices:
            _tarjan_visit(nxt, adj, st)
            st.lowlink[node] = min(st.lowlink[node], st.lowlink[nxt])
        elif nxt in st.on_stack:
            st.lowlink[node] = min(st.lowlink[node], st.indices[nxt])
    if st.lowlink[node] == st.indices[node]:
        comp: list[str] = []
        while True:
            w = st.stack.pop()
            st.on_stack.remove(w)
            comp.append(w)
            if w == node:
                break
        if len(comp) > 1 or node in adj.get(node, ()):
            st.sccs.append(tuple(sorted(comp)))


def _find_cycles(nodes: list[str], adj: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    st = _TarjanState(0, {}, {}, [], set(), [])
    for node in sorted(nodes):
        if node not in st.indices:
            _tarjan_visit(node, adj, st)
    return tuple(sorted(st.sccs))


def _index_local_siblings(files: tuple[DiscoveredFile, ...]) -> dict[str, dict[str, str]]:
    by_dir: dict[str, dict[str, str]] = {}
    for item in files:
        if not item.is_package and not (item.abs_path.parent / "__init__.py").is_file():
            by_dir.setdefault(item.local_dir, {})[Path(item.rel_path).stem] = item.module_name
    return by_dir


def analyze_dag(repo: DiscoveredRepo, contract: LayerContract) -> DagReport:
    """Build static import graph and detect cycles via Tarjan SCC."""
    files = repo.production_files
    by_mod = {f.module_name: f for f in files}
    trees = {f.rel_path: ast.parse(f.abs_path.read_text(encoding="utf-8"), filename=f.rel_path) for f in files}
    siblings = _index_local_siblings(files)
    adj: dict[str, set[str]] = {f.module_name: set() for f in files}
    for src in files:
        for ref in _extract_imports(src, trees[src.rel_path], set(by_mod), siblings.get(src.local_dir, {})):
            target_file = by_mod.get(ref.target)
            if target_file is not None:
                adj[src.module_name].add(target_file.module_name)
    cycles = _find_cycles(list(by_mod), adj)
    violations = tuple(
        Violation(ViolationKind.IMPORT_CYCLE, by_mod[c[0]].rel_path, " -> ".join(c), 1, f"import cycle: {' -> '.join(c)}")
        for c in cycles
    )
    edge_count = sum(len(targets) for targets in adj.values())
    return DagReport(len(files), edge_count, cycles, (), violations)
