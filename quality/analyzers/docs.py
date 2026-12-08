"""Per-module User/Consumer and Maintainer docstring conformance analyzer.

User docs:
    Call `analyze_docs(repo)` to verify every production Python module includes
    both a User/Consumer section and a Maintainer/Developer section in its
    module docstring.

Maintainer docs:
    Depends on `quality.discovery` and `quality.schema` (stdlib `ast` + `re`).
    Matches repository docstring headers (`User docs:`, `User / Consumer:`,
    `Maintainer docs:`, `Developer / Maintainer:`).
"""
from __future__ import annotations

import ast
import re

from quality.discovery import DiscoveredRepo
from quality.schema import DocsReport, Violation, ViolationKind

_USER_SECTION_RE = re.compile(r"(?im)^\s*(?:user(?:\s*/\s*consumer)?|consumer)(?:\s+docs?)?\s*:")
_MAINTAINER_SECTION_RE = re.compile(
    r"(?im)^\s*(?:developer(?:\s*/\s*maintainer)?|maintainer(?:\s*/\s*developer)?)(?:\s+docs?)?\s*:"
)


def _missing_detail(has_user: bool, has_maintainer: bool) -> str | None:
    if has_user and has_maintainer:
        return None
    if not has_user and not has_maintainer:
        return "module docstring missing User/Consumer and Maintainer sections"
    if not has_user:
        return "module docstring missing User/Consumer section"
    return "module docstring missing Maintainer section"


def analyze_docs(repo: DiscoveredRepo) -> DocsReport:
    """Verify User/Consumer and Maintainer docstring sections across production modules."""
    documented = 0
    missing_user = 0
    missing_maintainer = 0
    violations: list[Violation] = []
    for item in repo.production_files:
        tree = ast.parse(item.abs_path.read_text(encoding="utf-8"), filename=item.rel_path)
        doc = ast.get_docstring(tree) or ""
        has_user = bool(_USER_SECTION_RE.search(doc))
        has_maintainer = bool(_MAINTAINER_SECTION_RE.search(doc))
        detail = _missing_detail(has_user, has_maintainer)
        if detail is None:
            documented += 1
        else:
            if not has_user:
                missing_user += 1
            if not has_maintainer:
                missing_maintainer += 1
            violations.append(
                Violation(ViolationKind.MISSING_DOC_SECTION, item.rel_path, item.module_name, 1, detail)
            )
    violations.sort(key=lambda v: (v.path, v.symbol))
    return DocsReport(
        module_count=len(repo.production_files),
        documented_count=documented,
        missing_user_count=missing_user,
        missing_maintainer_count=missing_maintainer,
        violations=tuple(violations),
    )
