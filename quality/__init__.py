"""Deterministic code-quality and architectural-conformance analyzers.

User docs:
    Import public models and runner helpers from `quality` or execute the CLI
    via `python3 -m quality check` / `python3 -m quality report --json`.

Maintainer docs:
    Public facade for the stdlib-only `quality` package. Never imports
    `quality.cli` so the module DAG remains strictly one-way and acyclic.
"""
from __future__ import annotations

__all__: list[str] = []
