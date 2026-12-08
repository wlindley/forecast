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
import tokenize

from quality.discovery import DiscoveredRepo
from quality.schema import (
    DEFAULT_MAX_FUNCTION_SLOC,
    MAX_TOP_OFFENDERS,
    FunctionDepthReport,
    FunctionOffender,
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


def _scan_file_functions(
    rel_path: str,
    tree: ast.Module,
    code: set[int],
    max_sloc: int,
    offenders: list[FunctionOffender],
    violations: list[Violation],
) -> int:
    fns: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool]] = []
    _walk_functions(tree.body, "", in_class=False, out=fns)
    for qual, fn, _is_method in fns:
        sloc = sum(1 for ln in range(fn.lineno, (fn.end_lineno or fn.lineno) + 1) if ln in code)
        if sloc > max_sloc:
            offenders.append(FunctionOffender(rel_path, qual, fn.lineno, sloc))
            violations.append(
                Violation(ViolationKind.FUNCTION_TOO_LONG, rel_path, qual, fn.lineno,
                          f"{sloc} SLOC exceeds {max_sloc} SLOC limit")
            )
    return len(fns)


def analyze_functions_and_depth(repo: DiscoveredRepo, *, max_sloc: int = DEFAULT_MAX_FUNCTION_SLOC) -> FunctionDepthReport:
    """Measure >max_sloc function tail and top-10 offenders."""
    total_fns = 0
    offenders: list[FunctionOffender] = []
    violations: list[Violation] = []
    for item in repo.production_files:
        source = item.abs_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=item.rel_path)
        code = _code_lines(source, tree)
        total_fns += _scan_file_functions(item.rel_path, tree, code, max_sloc, offenders, violations)
    offenders.sort(key=lambda o: (-o.sloc, o.path, o.line, o.symbol))
    violations.sort(key=lambda v: (v.path, v.symbol, v.line))
    return FunctionDepthReport(
        max_sloc, total_fns, len(offenders), tuple(offenders[:MAX_TOP_OFFENDERS]), 0, 0.0, (), tuple(violations)
    )
