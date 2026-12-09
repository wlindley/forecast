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

from quality.contract import LayerContract, PackageSpec
from quality.discovery import DiscoveredFile, DiscoveredRepo
from quality.schema import DagEdge, DagNode, DagReport, PackageExportMetric, Violation, ViolationKind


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


def _extract_all_names(tree: ast.Module) -> tuple[bool, int]:
    for stmt in tree.body:
        val: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
                val = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
            val = stmt.value
        if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            names = [e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            return True, len(names)
    return False, 0


def _count_implicit_exports(tree: ast.Module) -> int:
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Import):
            names.update((a.asname or a.name.split(".")[0]) for a in stmt.names)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
            names.update((a.asname or a.name) for a in stmt.names if a.name != "*")
    return sum(1 for n in names if not n.startswith("_"))


def _measure_package_exports(files: tuple[DiscoveredFile, ...], trees: dict[str, ast.Module], contract: LayerContract) -> tuple[PackageExportMetric, ...]:
    pkg_inits = {f.module_name: f for f in files if f.is_package}
    metrics: list[PackageExportMetric] = []
    for pkg in sorted(contract.packages, key=lambda p: p.name):
        init_file = next((pkg_inits[r] for r in pkg.import_roots if r in pkg_inits), None)
        if init_file is None:
            metrics.append(PackageExportMetric(pkg.name, 0, False))
            continue
        tree = trees[init_file.rel_path]
        has_all, count = _extract_all_names(tree)
        metrics.append(PackageExportMetric(pkg.name, count if has_all else _count_implicit_exports(tree), has_all))
    return tuple(metrics)


def _reaches_past_subpackage(target_mod: str, pkg_modules: set[str]) -> bool:
    parts = target_mod.split(".")
    return len(parts) >= 3 and any(".".join(parts[:i]) in pkg_modules for i in range(2, len(parts)))


def _add_violation(
    out: dict[tuple[ViolationKind, str, str], Violation],
    kind: ViolationKind,
    path: str,
    symbol: str,
    line: int,
    detail: str,
) -> None:
    out.setdefault((kind, path, symbol), Violation(kind, path, symbol, line, detail))


def _check_import_rules(
    src: DiscoveredFile,
    ref: _ImportRef,
    src_pkg: PackageSpec,
    target_pkg: PackageSpec,
    contract: LayerContract,
    pkg_modules: set[str],
    out: dict[tuple[ViolationKind, str, str], Violation],
) -> None:
    is_ep = contract.is_entrypoint(src.rel_path)
    if target_pkg.name != src_pkg.name:
        if target_pkg.name not in src_pkg.allowed_dependencies:
            _add_violation(out, ViolationKind.LAYER_VIOLATION, src.rel_path, ref.target, ref.line,
                           f"{src_pkg.name} cannot depend on {target_pkg.name}")
        if ref.target not in target_pkg.public_entrypoints:
            _add_violation(out, ViolationKind.DEEP_IMPORT, src.rel_path, ref.target, ref.line,
                           f"cross-package import bypasses {target_pkg.name} public entrypoints")
            if is_ep:
                _add_violation(out, ViolationKind.THIN_ENTRYPOINT, src.rel_path, ref.target, ref.line,
                               f"entrypoint bypasses {target_pkg.name} public entrypoints")
    elif is_ep and _reaches_past_subpackage(ref.target, pkg_modules):
        _add_violation(out, ViolationKind.THIN_ENTRYPOINT, src.rel_path, ref.target, ref.line,
                       f"entrypoint reaches past subpackage __init__.py facade into {ref.target}")


def _index_local_siblings(files: tuple[DiscoveredFile, ...]) -> dict[str, dict[str, str]]:
    by_dir: dict[str, dict[str, str]] = {}
    for item in files:
        if not item.is_package and not (item.abs_path.parent / "__init__.py").is_file():
            by_dir.setdefault(item.local_dir, {})[Path(item.rel_path).stem] = item.module_name
    return by_dir


def _record_file_edges(
    src: DiscoveredFile,
    tree: ast.Module,
    by_mod: dict[str, DiscoveredFile],
    siblings: dict[str, dict[str, str]],
    contract: LayerContract,
    pkg_modules: set[str],
    adj: dict[str, set[str]],
    violations: dict[tuple[ViolationKind, str, str], Violation],
) -> None:
    src_pkg = contract.package_by_name(src.package)
    for ref in _extract_imports(src, tree, set(by_mod), siblings.get(src.local_dir, {})):
        target_file = by_mod.get(ref.target)
        target_pkg = (
            contract.package_by_name(target_file.package)
            if target_file is not None
            else contract.package_for_import_root(ref.target.split(".")[0])
        )
        if target_pkg is None:
            continue
        if target_file is not None:
            adj[src.module_name].add(target_file.module_name)
        _check_import_rules(src, ref, src_pkg, target_pkg, contract, pkg_modules, violations)


_EDGE_RULE_KINDS: tuple[ViolationKind, ...] = (
    ViolationKind.LAYER_VIOLATION,
    ViolationKind.DEEP_IMPORT,
    ViolationKind.THIN_ENTRYPOINT,
)


def _compute_layer_bands(contract: LayerContract) -> dict[str, int]:
    """Compute topological layer band (0 = foundation, 1+ = higher layers)."""
    by_name = {pkg.name: pkg for pkg in contract.packages}
    bands: dict[str, int] = {}
    while len(bands) < len(by_name):
        for name, pkg in sorted(by_name.items()):
            if name in bands:
                continue
            if all(dep in bands for dep in pkg.allowed_dependencies):
                bands[name] = 0 if not pkg.allowed_dependencies else 1 + max(bands[dep] for dep in pkg.allowed_dependencies)
    return bands


def _build_dag_nodes(files: tuple[DiscoveredFile, ...], contract: LayerContract, bands: dict[str, int]) -> tuple[DagNode, ...]:
    nodes = [
        DagNode(f.module_name, f.rel_path, f.package, bands[f.package], f.is_package, contract.is_entrypoint(f.rel_path))
        for f in files
    ]
    return tuple(sorted(nodes, key=lambda n: (n.layer_band, n.package, n.module)))


def _build_dag_edges(
    by_mod: dict[str, DiscoveredFile],
    adj: dict[str, set[str]],
    cycles: tuple[tuple[str, ...], ...],
    violations: dict[tuple[ViolationKind, str, str], Violation],
) -> tuple[DagEdge, ...]:
    scc_id: dict[str, int] = {mod: idx for idx, comp in enumerate(cycles) for mod in comp}
    edges: list[DagEdge] = []
    for src_mod in sorted(adj):
        src_file = by_mod[src_mod]
        for dst_mod in sorted(adj[src_mod]):
            dst_file = by_mod[dst_mod]
            kinds = [k for k in _EDGE_RULE_KINDS if (k, src_file.rel_path, dst_mod) in violations]
            if src_mod in scc_id and scc_id.get(dst_mod) == scc_id[src_mod]:
                kinds.append(ViolationKind.IMPORT_CYCLE)
            edges.append(
                DagEdge(src_mod, dst_mod, src_file.package, dst_file.package, src_file.package != dst_file.package, tuple(kinds))
            )
    return tuple(edges)


def analyze_dag(repo: DiscoveredRepo, contract: LayerContract) -> DagReport:
    """Build static import graph and check cycles, layers, deep imports, and exports."""
    files = repo.production_files
    by_mod = {f.module_name: f for f in files}
    pkg_modules = {f.module_name for f in files if f.is_package}
    trees = {f.rel_path: ast.parse(f.abs_path.read_text(encoding="utf-8"), filename=f.rel_path) for f in files}
    siblings = _index_local_siblings(files)
    adj: dict[str, set[str]] = {f.module_name: set() for f in files}
    violations: dict[tuple[ViolationKind, str, str], Violation] = {}
    for src in files:
        _record_file_edges(src, trees[src.rel_path], by_mod, siblings, contract, pkg_modules, adj, violations)
    cycles = _find_cycles(list(by_mod), adj)
    for cycle in cycles:
        first = by_mod[cycle[0]]
        sym = " -> ".join(cycle)
        violations[(ViolationKind.IMPORT_CYCLE, first.rel_path, sym)] = Violation(
            ViolationKind.IMPORT_CYCLE, first.rel_path, sym, 1, f"import cycle: {sym}"
        )
    ordered = tuple(sorted(violations.values(), key=lambda v: (v.kind.value, v.path, v.symbol, v.line)))
    nodes = _build_dag_nodes(files, contract, _compute_layer_bands(contract))
    edges = _build_dag_edges(by_mod, adj, cycles, violations)
    return DagReport(len(files), len(edges), cycles, _measure_package_exports(files, trees, contract), ordered, nodes, edges)
