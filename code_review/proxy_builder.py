"""Deterministic D1–D4 proxy calculator attached *after* LLM qualitative scoring.

User docs:
    Call `build_module_proxies(unit, report, hotspot, branch_coverage_pct)` to
    assemble paired deterministic proxies alongside LLM dimension scores.

Maintainer docs:
    Depends on `code_review.context_extractor`, `code_review.proxies`,
    `quality` (public facade), and `status_page` (public facade). Kept strictly
    separate from `prompts.py` so deterministic proxies never leak into judge
    prompts.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping

from code_review.context_extractor import ReviewUnitContext
from code_review.proxies import D1Proxy, D2Proxy, D3Proxy, D4Proxy, ModuleProxies
from quality import ModuleDepthMetric, QualityReport, ViolationKind
from status_page import HotspotEntry

_BOUNDARY_KINDS: frozenset[ViolationKind] = frozenset({
    ViolationKind.IMPORT_CYCLE, ViolationKind.LAYER_VIOLATION,
    ViolationKind.DEEP_IMPORT, ViolationKind.THIN_ENTRYPOINT,
})
_ENUM_BASES: frozenset[str] = frozenset({"Enum", "StrEnum", "IntEnum", "Flag", "IntFlag"})


def _is_frozen_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        if isinstance(dec, ast.Call):
            name = dec.func.id if isinstance(dec.func, ast.Name) else (dec.func.attr if isinstance(dec.func, ast.Attribute) else "")
            if name == "dataclass" and any(kw.arg == "frozen" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in dec.keywords):
                return True
    return False


def _is_enum_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
        if name in _ENUM_BASES:
            return True
    return False


def _is_typed_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> bool:
    params = [*fn.args.posonlyargs, *fn.args.args]
    if is_method and params and params[0].arg in ("self", "cls"):
        params = params[1:]
    params.extend(fn.args.kwonlyargs)
    if fn.args.vararg:
        params.append(fn.args.vararg)
    if fn.args.kwarg:
        params.append(fn.args.kwarg)
    params_typed = all(p.annotation is not None for p in params)
    return params_typed and (fn.returns is not None or fn.name == "__init__")


def _d4_ast_stats(tree: ast.Module) -> tuple[int, int, float, bool]:
    frozen_dc, enums, total_pub, typed_pub, has_all = 0, 0, 0, 0, False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
            has_all = True
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            frozen_dc += int(_is_frozen_dataclass(stmt))
            enums += int(_is_enum_class(stmt))
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not member.name.startswith("_") or member.name == "__init__"):
                    total_pub += 1
                    typed_pub += int(_is_typed_fn(member, is_method=True))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
            total_pub += 1
            typed_pub += int(_is_typed_fn(stmt, is_method=False))
    ratio = (typed_pub / total_pub) if total_pub > 0 else 1.0
    return frozen_dc, enums, ratio, has_all


def _has_assertion(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            callee = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if callee.startswith("assert") or callee == "fail":
                return True
    return False


def _test_ast_stats(test_sources: Mapping[str, str]) -> tuple[int, int, int]:
    methods, zero_asserts, private_refs = 0, 0, 0
    for src in test_sources.values():
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                methods += 1
                if not _has_assertion(node):
                    zero_asserts += 1
            elif isinstance(node, ast.Attribute) and node.attr.startswith("_") and not (node.attr.startswith("__") and node.attr.endswith("__")):
                if not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                    private_refs += 1
    return methods, zero_asserts, private_refs


def _count_pass_throughs(tree: ast.Module) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body[1:] if (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)) else node.body
            if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call):
                call = body[0].value
                if all(isinstance(a, ast.Name) for a in call.args) and all(isinstance(k.value, ast.Name) for k in call.keywords):
                    count += 1
    return count


def _build_d1_proxy(rel: str, tree: ast.Module, depth: ModuleDepthMetric | None, report: QualityReport) -> D1Proxy:
    boundary_viols = sum(1 for v in report.dag.violations if v.path == rel and v.kind in _BOUNDARY_KINDS)
    return D1Proxy(
        depth_ratio=depth.depth_ratio if depth else 0.0,
        public_symbol_count=depth.public_symbol_count if depth else 0,
        pass_through_count=_count_pass_throughs(tree),
        boundary_violation_count=boundary_viols,
    )


def _build_d2_proxy(rel: str, sloc: int, hotspot: HotspotEntry | None, report: QualityReport) -> D2Proxy:
    over_limit = sum(1 for v in report.fn_depth.violations if v.path == rel and v.kind is ViolationKind.FUNCTION_TOO_LONG)
    return D2Proxy(
        sloc=sloc,
        hotspot_rank=hotspot.hotspot_rank if hotspot else 0.0,
        weighted_revisions=hotspot.weighted_revisions if hotspot else 0.0,
        relative_churn=hotspot.relative_churn if hotspot else 0.0,
        over_limit_function_count=over_limit,
    )


def _build_d3_proxy(unit: ReviewUnitContext, report: QualityReport, branch_coverage_pct: float | None) -> D3Proxy:
    test_paths = {t.rel_path for t in unit.test_files}
    test_viols = sum(1 for v in report.tests.violations if v.path in test_paths)
    t_methods, zero_asserts, priv_refs = _test_ast_stats(unit.test_sources)
    return D3Proxy(
        test_path=unit.test_files[0].rel_path if unit.test_files else None,
        test_method_count=t_methods,
        branch_coverage_pct=branch_coverage_pct,
        test_hygiene_violation_count=test_viols,
        zero_assertion_test_count=zero_asserts,
        private_attr_access_count=priv_refs,
    )


def build_module_proxies(
    unit: ReviewUnitContext,
    report: QualityReport,
    hotspot: HotspotEntry | None,
    branch_coverage_pct: float | None,
) -> ModuleProxies:
    """Build all four deterministic proxy bundles for `unit` from static analysis and git metrics."""
    rel = unit.file.rel_path
    depth = next((m for m in report.fn_depth.module_depths if m.path == rel), None)
    tree = ast.parse(unit.module_source, filename=rel)
    frozen_dc, enums, typed_ratio, has_all = _d4_ast_stats(tree)
    d4 = D4Proxy(depth.public_signature_weight if depth else 0, frozen_dc, enums, typed_ratio, has_all)
    return ModuleProxies(
        d1=_build_d1_proxy(rel, tree, depth, report),
        d2=_build_d2_proxy(rel, unit.sloc, hotspot, report),
        d3=_build_d3_proxy(unit, report, branch_coverage_pct),
        d4=d4,
    )
