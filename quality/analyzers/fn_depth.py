"""Function-size tail (>30 SLOC) and Ousterhout module-depth pincer analyzer.

User docs:
    Call `analyze_functions_and_depth(repo, max_sloc=30)` to detect functions
    exceeding 30 SLOC (excluding docstrings, comments, blank lines, and
    decorators) alongside pass-through and module-depth Goodhart pincers.

Maintainer docs:
    Depends on `quality.discovery` and `quality.schema` (stdlib `ast`,
    `tokenize`, `statistics`). Tracks tail counts and top-10 offenders only—
    never mean function length—paired with shallow-ification pincers.
"""
from __future__ import annotations

import ast
import io
import statistics
import tokenize

from quality.discovery import DiscoveredRepo
from quality.schema import (
    DEFAULT_MAX_FUNCTION_SLOC,
    MAX_TOP_OFFENDERS,
    FunctionDepthReport,
    FunctionOffender,
    ModuleDepthMetric,
    Violation,
    ViolationKind,
)

_NON_CODE_TOKENS: frozenset[int] = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
)
_PROPERTY_DECORATORS: frozenset[str] = frozenset({"property", "cached_property"})


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                end = first.end_lineno or first.lineno
                lines.update(range(first.lineno, end + 1))
    return lines


def _code_lines(source: str, tree: ast.AST) -> set[int]:
    doc_lines = _docstring_lines(tree)
    code: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in _NON_CODE_TOKENS or tok.type == getattr(tokenize, "TYPE_COMMENT", -1):
            continue
        start_line, end_line = tok.start[0], tok.end[0]
        for ln in range(start_line, end_line + 1):
            if ln not in doc_lines:
                code.add(ln)
    return code


def _is_property(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        name = dec.id if isinstance(dec, ast.Name) else (dec.attr if isinstance(dec, ast.Attribute) else "")
        if name in _PROPERTY_DECORATORS:
            return True
    return False


def _param_names(args: ast.arguments, *, strip_self: bool) -> list[str]:
    names = [a.arg for a in (*args.posonlyargs, *args.args)]
    if strip_self and names and names[0] in ("self", "cls"):
        names = names[1:]
    names.extend(a.arg for a in args.kwonlyargs)
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _is_pass_through(node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> bool:
    if _is_property(node):
        return False
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
        return False
    call = body[0].value
    passed: list[str] = []
    for arg in call.args:
        if isinstance(arg, ast.Name):
            passed.append(arg.id)
        elif isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
            passed.append(arg.value.id)
        else:
            return False
    for kw in call.keywords:
        if not isinstance(kw.value, ast.Name):
            return False
        passed.append(kw.value.id)
    declared = _param_names(node.args, strip_self=is_method)
    return sorted(passed) == sorted(declared) and len(passed) == len(declared)


def _walk_functions(
    stmts: list[ast.stmt],
    prefix: str,
    *,
    in_class: bool,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool]],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
            out.append((qual, stmt, in_class))
            _walk_functions(stmt.body, qual, in_class=False, out=out)
        elif isinstance(stmt, ast.ClassDef):
            qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
            _walk_functions(stmt.body, qual, in_class=True, out=out)


def _explicit_all(tree: ast.Module) -> set[str] | None:
    for stmt in tree.body:
        val: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
            val = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
            val = stmt.value
        if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            return {e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return None


def _class_signature_weight(cls: ast.ClassDef) -> int:
    weight = 1
    has_init = False
    field_count = 0
    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == "__init__":
                has_init = True
                weight += 1 + len(_param_names(stmt.args, strip_self=True))
            elif not stmt.name.startswith("_"):
                weight += 1 + len(_param_names(stmt.args, strip_self=True))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and not stmt.target.id.startswith("_"):
            field_count += 1
    return weight + (0 if has_init else field_count)


def _module_depth(path: str, tree: ast.Module, code_lines: set[int]) -> ModuleDepthMetric | None:
    allowed = _explicit_all(tree)
    symbols = 0
    weight = 0
    seen: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (stmt.name in allowed if allowed is not None else not stmt.name.startswith("_")):
                symbols += 1
                weight += 1 + len(_param_names(stmt.args, strip_self=False))
                seen.add(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            if (stmt.name in allowed if allowed is not None else not stmt.name.startswith("_")):
                symbols += 1
                weight += _class_signature_weight(stmt)
                seen.add(stmt.name)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)] if isinstance(stmt, ast.Assign) else (
                [stmt.target.id] if isinstance(stmt.target, ast.Name) else []
            )
            for name in targets:
                if name not in seen and name != "__all__" and (name in allowed if allowed is not None else not name.startswith("_")):
                    symbols += 1
                    weight += 1
                    seen.add(name)
    if weight == 0 or not code_lines:
        return None
    return ModuleDepthMetric(path, len(code_lines), symbols, weight, round(len(code_lines) / weight, 2))


def _scan_file_functions(
    rel_path: str,
    tree: ast.Module,
    code: set[int],
    max_sloc: int,
    offenders: list[FunctionOffender],
    violations: list[Violation],
) -> tuple[int, int]:
    fns: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool]] = []
    _walk_functions(tree.body, "", in_class=False, out=fns)
    pass_throughs = 0
    for qual, fn, is_method in fns:
        sloc = sum(1 for ln in range(fn.lineno, (fn.end_lineno or fn.lineno) + 1) if ln in code)
        if sloc > max_sloc:
            offenders.append(FunctionOffender(rel_path, qual, fn.lineno, sloc))
            violations.append(
                Violation(ViolationKind.FUNCTION_TOO_LONG, rel_path, qual, fn.lineno,
                          f"{sloc} SLOC exceeds {max_sloc} SLOC limit")
            )
        if _is_pass_through(fn, is_method=is_method):
            pass_throughs += 1
    return len(fns), pass_throughs


def analyze_functions_and_depth(repo: DiscoveredRepo, *, max_sloc: int = DEFAULT_MAX_FUNCTION_SLOC) -> FunctionDepthReport:
    """Measure >max_sloc function tail, pass-through count, and module depth ratios."""
    total_fns = 0
    pass_throughs = 0
    offenders: list[FunctionOffender] = []
    violations: list[Violation] = []
    depths: list[ModuleDepthMetric] = []
    for item in repo.production_files:
        source = item.abs_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=item.rel_path)
        code = _code_lines(source, tree)
        count, pts = _scan_file_functions(item.rel_path, tree, code, max_sloc, offenders, violations)
        total_fns += count
        pass_throughs += pts
        depth = _module_depth(item.rel_path, tree, code)
        if depth is not None:
            depths.append(depth)
    offenders.sort(key=lambda o: (-o.sloc, o.path, o.line, o.symbol))
    violations.sort(key=lambda v: (v.path, v.symbol, v.line))
    median_depth = round(statistics.median([d.depth_ratio for d in depths]), 2) if depths else 0.0
    return FunctionDepthReport(
        max_sloc, total_fns, len(offenders), tuple(offenders[:MAX_TOP_OFFENDERS]),
        pass_throughs, median_depth, tuple(depths), tuple(violations),
    )
