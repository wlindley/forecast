"""Test-double hygiene, mock ban, boundary discipline, and Goodhart pincer analyzer.

User docs:
    Call `analyze_test_hygiene(repo)` to enforce zero mocking frameworks
    (`unittest.mock`, `MagicMock`, `Mock`, `AsyncMock`, `patch`), centralize
    fakes in `*/tests/fakes.py` implementing `boundaries/` interfaces or
    production domain `ABC`s, and track zero-assertion tests and private
    attribute accesses.

Maintainer docs:
    Depends on `quality.discovery` and `quality.schema` (stdlib `ast` + `re`).
    External I/O protocols remain restricted to `*boundaries*` modules, while
    production classes inheriting from `abc.ABC` / `abc.ABCMeta` (including
    package re-exports) are also valid bases in `tests/fakes.py`. Zero-assertion
    test counts and `obj._private` accesses are emitted as informational pincer
    metrics (not gated violations) for Phase 1b.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass

from quality.discovery import DiscoveredFile, DiscoveredRepo
from quality.schema import TestHygieneReport, Violation, ViolationKind

_MOCK_CLASSES: frozenset[str] = frozenset({"MagicMock", "Mock", "AsyncMock"})
_FAKE_NAME_RE = re.compile(r"(fake|stub|dummy|spy|inmemory|in_memory)", re.IGNORECASE)


@dataclass
class _FileMetrics:
    test_methods: int = 0
    zero_asserts: int = 0
    private_accesses: int = 0


def _is_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.id if isinstance(target, ast.Name) else (target.attr if isinstance(target, ast.Attribute) else "")
        if name == "dataclass":
            return True
    return False


def _base_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        prefix = _base_name(expr.value)
        return f"{prefix}.{expr.attr}" if prefix else expr.attr
    if isinstance(expr, ast.Subscript):
        return _base_name(expr.value)
    return ""


def _is_test_case(cls: ast.ClassDef) -> bool:
    return any(_base_name(b).endswith("TestCase") for b in cls.bases)


def _add_unique(
    out: dict[tuple[ViolationKind, str, str], Violation],
    kind: ViolationKind,
    path: str,
    symbol: str,
    line: int,
    detail: str,
) -> None:
    out.setdefault((kind, path, symbol), Violation(kind, path, symbol, line, detail))


def _scan_mock_usages(rel_path: str, tree: ast.AST, out: dict[tuple[ViolationKind, str, str], Violation]) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("unittest.mock", "mock") or alias.name.startswith("unittest.mock."):
                    _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, alias.name, node.lineno, "mocking frameworks are forbidden")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "unittest.mock" or mod.startswith("unittest.mock.") or mod == "mock":
                _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, mod, node.lineno, "mocking frameworks are forbidden")
            elif mod == "unittest" and any(a.name == "mock" for a in node.names):
                _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, "unittest.mock", node.lineno, "mocking frameworks are forbidden")
        elif isinstance(node, ast.Name) and node.id in _MOCK_CLASSES:
            _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, node.id, node.lineno, f"mock symbol {node.id!r} is forbidden")
        elif isinstance(node, ast.Attribute) and node.attr in _MOCK_CLASSES:
            _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, node.attr, node.lineno, f"mock symbol {node.attr!r} is forbidden")
        elif isinstance(node, ast.Call):
            callee = _base_name(node.func)
            if "patch" in callee.split("."):
                _add_unique(out, ViolationKind.MOCK_IMPORT, rel_path, "patch", node.lineno, "mock patch() is forbidden")


def _abc_markers(tree: ast.Module) -> tuple[set[str], set[str]]:
    bases: set[str] = set()
    metas: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "abc":
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "ABC":
                    bases.add(local)
                elif alias.name == "ABCMeta":
                    metas.add(local)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "abc":
                    mod = alias.asname or alias.name
                    bases.add(f"{mod}.ABC")
                    metas.add(f"{mod}.ABCMeta")
    return bases, metas


def _is_abc_def(cls: ast.ClassDef, abc_bases: set[str], abc_metas: set[str], known_abcs: set[str]) -> bool:
    if any(_base_name(b) in abc_bases or _base_name(b) in known_abcs for b in cls.bases):
        return True
    return any(kw.arg == "metaclass" and _base_name(kw.value) in abc_metas for kw in cls.keywords)


def _resolve_from_module(src: DiscoveredFile, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module or None
    base_parts = src.module_name.split(".") if src.is_package else src.module_name.split(".")[:-1]
    drop = node.level - 1
    if drop > len(base_parts):
        return None
    prefix = base_parts[: len(base_parts) - drop]
    if node.module:
        prefix.extend(node.module.split("."))
    return ".".join(prefix) if prefix else None


def _propagate_module_abcs(item: DiscoveredFile, tree: ast.Module, abcs: dict[str, set[str]]) -> bool:
    abc_bases, abc_metas = _abc_markers(tree)
    mod_set = abcs.setdefault(item.module_name, set())
    before = len(mod_set)
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            target = _resolve_from_module(item, node)
            target_abcs = abcs.get(target, ()) if target else ()
            for alias in node.names:
                if alias.name in target_abcs:
                    mod_set.add(alias.asname or alias.name)
        elif isinstance(node, ast.ClassDef) and _is_abc_def(node, abc_bases, abc_metas, mod_set):
            mod_set.add(node.name)
    return len(mod_set) > before


def _discover_production_abcs(repo: DiscoveredRepo) -> dict[str, set[str]]:
    parsed = [
        (item, ast.parse(item.abs_path.read_text(encoding="utf-8"), filename=item.rel_path))
        for item in repo.production_files
    ]
    abcs: dict[str, set[str]] = {}
    changed = True
    while changed:
        changed = False
        for item, tree in parsed:
            if _propagate_module_abcs(item, tree, abcs):
                changed = True
    return {mod: names for mod, names in abcs.items() if names}


def _valid_fake_bases(
    tree: ast.Module, prod_abcs: Mapping[str, set[str]]
) -> tuple[set[str], set[str], dict[str, str]]:
    direct_names: set[str] = set()
    boundary_aliases: set[str] = set()
    abc_mod_aliases: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            is_boundary = "boundaries" in node.module.split(".")
            mod_abcs = prod_abcs.get(node.module, ())
            for alias in node.names:
                local = alias.asname or alias.name
                if is_boundary or alias.name in mod_abcs:
                    direct_names.add(local)
                elif f"{node.module}.{alias.name}" in prod_abcs:
                    abc_mod_aliases[local] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name
                if "boundaries" in alias.name.split("."):
                    boundary_aliases.add(local)
                if alias.name in prod_abcs:
                    abc_mod_aliases[local] = alias.name
    return direct_names, boundary_aliases, abc_mod_aliases


def _inherits_boundary(
    cls: ast.ClassDef,
    direct: set[str],
    mod_aliases: set[str],
    abc_mod_aliases: Mapping[str, str],
    prod_abcs: Mapping[str, set[str]],
    valid_local: set[str],
) -> bool:
    for base in cls.bases:
        name = _base_name(base)
        if name in direct or name in valid_local:
            return True
        if "." in name:
            prefix, attr = name.rsplit(".", 1)
            if prefix in mod_aliases:
                return True
            if prefix in abc_mod_aliases and attr in prod_abcs.get(abc_mod_aliases[prefix], ()):
                return True
    return False


def _scan_fakes(
    rel_path: str,
    is_fakes_file: bool,
    tree: ast.Module,
    prod_abcs: Mapping[str, set[str]],
    out: dict[tuple[ViolationKind, str, str], Violation],
) -> None:
    direct, mod_aliases, abc_aliases = _valid_fake_bases(tree, prod_abcs) if is_fakes_file else (set(), set(), {})
    valid_local: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or _is_test_case(node) or _is_dataclass(node):
            continue
        if is_fakes_file:
            if _inherits_boundary(node, direct, mod_aliases, abc_aliases, prod_abcs, valid_local):
                valid_local.add(node.name)
            else:
                _add_unique(
                    out, ViolationKind.FAKE_MISSING_BOUNDARY, rel_path, node.name, node.lineno,
                    f"fake {node.name!r} in fakes.py must implement a boundaries/ interface or production ABC",
                )
        elif _FAKE_NAME_RE.search(node.name):
            _add_unique(
                out, ViolationKind.STRAY_FAKE, rel_path, node.name, node.lineno,
                f"fake class {node.name!r} must live in a package tests/fakes.py",
            )


def _has_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            callee = _base_name(node.func)
            leaf = callee.rsplit(".", 1)[-1]
            if leaf.startswith("assert") or leaf == "fail" or callee == "pytest.raises":
                return True
    return False


def _scan_pincers(tree: ast.Module) -> _FileMetrics:
    metrics = _FileMetrics()
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and _is_test_case(stmt):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test_"):
                    metrics.test_methods += 1
                    if not _has_assertion(member):
                        metrics.zero_asserts += 1
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            metrics.test_methods += 1
            if not _has_assertion(stmt):
                metrics.zero_asserts += 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not (node.attr.startswith("__") and node.attr.endswith("__")):
            if not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                metrics.private_accesses += 1
    return metrics


def analyze_test_hygiene(repo: DiscoveredRepo) -> TestHygieneReport:
    """Scan all `*/tests/*.py` files for mocks, stray/unbounded fakes, and test pincers."""
    violations: dict[tuple[ViolationKind, str, str], Violation] = {}
    totals = _FileMetrics()
    prod_abcs = _discover_production_abcs(repo)
    for item in repo.test_files:
        tree = ast.parse(item.abs_path.read_text(encoding="utf-8"), filename=item.rel_path)
        _scan_mock_usages(item.rel_path, tree, violations)
        _scan_fakes(item.rel_path, item.abs_path.name == "fakes.py", tree, prod_abcs, violations)
        fm = _scan_pincers(tree)
        totals.test_methods += fm.test_methods
        totals.zero_asserts += fm.zero_asserts
        totals.private_accesses += fm.private_accesses
    ordered = tuple(sorted(violations.values(), key=lambda v: (v.kind.value, v.path, v.symbol, v.line)))
    return TestHygieneReport(
        test_file_count=len(repo.test_files),
        test_method_count=totals.test_methods,
        mock_usage_count=sum(1 for v in ordered if v.kind is ViolationKind.MOCK_IMPORT),
        stray_fake_count=sum(1 for v in ordered if v.kind is ViolationKind.STRAY_FAKE),
        fake_missing_boundary_count=sum(1 for v in ordered if v.kind is ViolationKind.FAKE_MISSING_BOUNDARY),
        zero_assertion_test_count=totals.zero_asserts,
        private_attr_access_count=totals.private_accesses,
        violations=ordered,
    )
