"""Public boundary interfaces and production adapters for `code_review`.

User docs:
    Import `JudgeRunner`, `AgyJudgeRunner`, `FallbackJudgeRunner`,
    `QuotaReader`, `AgyQuotaReader`, and `CommandRunner` from
    `code_review.boundaries` (or the top-level `code_review` facade).

Maintainer docs:
    Re-exports `code_review` boundary ABCs alongside `status_page` git/history
    boundary ABCs so higher layers and `code_review/tests/fakes.py` share one
    canonical boundary namespace.
"""
from __future__ import annotations

from code_review.boundaries.judge import (
    AgyJudgeRunner,
    CommandRunner,
    FallbackJudgeRunner,
    JudgeResult,
    JudgeRunner,
    SubprocessCommandRunner,
    is_quota_error,
)
from code_review.boundaries.quota import AgyQuotaReader, QuotaReader, parse_agy_usage_json
from status_page import GitHistoryReader, GitReader, HistoryStore

__all__ = [
    "AgyJudgeRunner",
    "AgyQuotaReader",
    "CommandRunner",
    "FallbackJudgeRunner",
    "GitHistoryReader",
    "GitReader",
    "HistoryStore",
    "JudgeResult",
    "JudgeRunner",
    "QuotaReader",
    "SubprocessCommandRunner",
    "is_quota_error",
    "parse_agy_usage_json",
]
