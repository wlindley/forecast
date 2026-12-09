"""Pure AST helpers for public API surface extraction and external symbol usage lookup.

User docs:
    Call `extract_public_api_surface(source)` to strip private implementation
    bodies while preserving `__all__`, public classes/fields, signatures, and
    1-line docstrings for Call B (D3 test review).

Maintainer docs:
    Leaf stdlib-only (`ast`) helper module imported by
    `code_review.context_extractor`. Keeps AST traversal isolated from repo
    discovery and file I/O.
"""
from __future__ import annotations

import ast


def defined_public_symbols(tree: ast.Module) -> frozenset[str]:
    """Return top-level non-private class, function, and constant names in `tree`."""
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            names.update(t.id for t in stmt.targets if isinstance(t, ast.Name) and not t.id.startswith("_"))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and not stmt.target.id.startswith("_"):
            names.add(stmt.target.id)
    return frozenset(names)


def _format_fn_stub(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    sig = f"{indent}{prefix}{node.name}({ast.unparse(node.args)}){ret}:"
    doc = ast.get_docstring(node)
    if doc:
        first = doc.splitlines()[0].strip()
        return f'{sig}\n{indent}    """{first}"""\n{indent}    ...'
    return f"{sig} ..."


def _format_class_stub(node: ast.ClassDef) -> str:
    bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
    lines = [f"class {node.name}{bases}:"]
    doc = ast.get_docstring(node)
    if doc:
        lines.append(f'    """{doc.splitlines()[0].strip()}"""')
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and not stmt.target.id.startswith("_"):
            lines.append(f"    {ast.unparse(stmt)}")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not stmt.name.startswith("_") or stmt.name == "__init__":
                lines.append(_format_fn_stub(stmt, indent="    "))
    if len(lines) == 1:
        lines.append("    ...")
    return "\n".join(lines)


def extract_public_api_surface(source: str) -> str:
    """Extract public classes, signatures, `__all__`, and 1-line docstrings without private bodies."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    blocks: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
            blocks.append(ast.unparse(stmt))
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            blocks.append(_format_class_stub(stmt))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
            blocks.append(_format_fn_stub(stmt))
    return "\n\n".join(blocks)


def imported_target_aliases(
    tree: ast.Module, target_mod: str, pkg_mod: str, public_syms: frozenset[str]
) -> tuple[set[str], set[int]]:
    """Return local alias names and import line numbers referencing `target_mod` or its package facade."""
    aliases: set[str] = set()
    import_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == target_mod or a.name.startswith(target_mod + "."):
                    aliases.add(a.asname or a.name.split(".")[0])
                    import_lines.add(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == target_mod:
                aliases.update((a.asname or a.name) for a in node.names if a.name != "*")
                import_lines.add(node.lineno)
            elif node.module == pkg_mod:
                matched = [a for a in node.names if a.name in public_syms]
                if matched:
                    aliases.update((a.asname or a.name) for a in matched)
                    import_lines.add(node.lineno)
    return aliases, import_lines


def usage_windows(
    tree: ast.Module, aliases: set[str], import_lines: set[int], total_lines: int, *, radius: int = 2
) -> list[tuple[int, int]]:
    """Return merged `[start, end]` line windows (`±radius`) around every usage of `aliases`."""
    hits = sorted({
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in aliases and node.lineno not in import_lines
    })
    windows: list[tuple[int, int]] = []
    for ln in hits:
        lo, hi = max(1, ln - radius), min(total_lines, ln + radius)
        if windows and lo <= windows[-1][1] + 1:
            windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
        else:
            windows.append((lo, hi))
    return windows
