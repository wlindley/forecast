"""Deterministic static analyzers for the `quality` conformance suite.

User docs:
    Call `analyze_dag`, `analyze_functions_and_depth`, `analyze_test_hygiene`,
    and `analyze_docs` directly or via `quality.runner.run_quality_analysis`.

Maintainer docs:
    Subpackage facade grouping the four stdlib-only AST/tokenize analyzers.
    Each analyzer is a pure function over `DiscoveredRepo` (and `LayerContract`
    for `dag`) returning its frozen report dataclass.
"""
from __future__ import annotations

from quality.analyzers.dag import analyze_dag
from quality.analyzers.docs import analyze_docs
from quality.analyzers.fn_depth import analyze_functions_and_depth
from quality.analyzers.tests_hygiene import analyze_test_hygiene

__all__ = [
    "analyze_dag",
    "analyze_docs",
    "analyze_functions_and_depth",
    "analyze_test_hygiene",
]
