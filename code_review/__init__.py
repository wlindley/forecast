"""Advisory anchored qualitative LLM code-review pipeline (Phase 2).

User docs:
    Execute nightly reviews via `python3 -m code_review run --repo-dir . --history-dir <dir>`
    or inspect the versioned BARS rubric via `python3 -m code_review rubric-info`.

Maintainer docs:
    Public facade for the Band-2 stdlib-only `code_review` package. Never
    imports `code_review.cli` so the internal module DAG stays strictly one-way.
"""
from __future__ import annotations

from code_review.boundaries import (
    AgyJudgeRunner,
    AgyQuotaReader,
    CommandRunner,
    FallbackJudgeRunner,
    JudgeResult,
    JudgeRunner,
    QuotaReader,
    SubprocessCommandRunner,
)
from code_review.models import (
    DEFAULT_AUDIT_UNITS,
    DEFAULT_MAX_CLAUDE_QUOTA_PCT,
    DEFAULT_MAX_UNITS,
    DEFAULT_MIN_MODULE_SLOC,
    DEFAULT_MODEL_CHAIN,
    DEFAULT_MONTHLY_BUDGET_USD,
    DIMENSION_IDS,
    AuditRecord,
    CacheKey,
    DimensionScore,
    Finding,
    ModuleProxies,
    ModuleReview,
    Polarity,
    QuotaUsage,
    SpendEntry,
    TokenUsage,
)
from code_review.pipeline import ReviewConfig, ReviewRunSummary, run_review_pipeline
from code_review.prompts import compute_prompt_hash
from code_review.rubrics import DimensionRubric, Rubric, load_default_rubric, load_rubric

__all__ = [
    "AgyJudgeRunner",
    "AgyQuotaReader",
    "AuditRecord",
    "CacheKey",
    "CommandRunner",
    "DEFAULT_AUDIT_UNITS",
    "DEFAULT_MAX_CLAUDE_QUOTA_PCT",
    "DEFAULT_MAX_UNITS",
    "DEFAULT_MIN_MODULE_SLOC",
    "DEFAULT_MODEL_CHAIN",
    "DEFAULT_MONTHLY_BUDGET_USD",
    "DIMENSION_IDS",
    "DimensionRubric",
    "DimensionScore",
    "FallbackJudgeRunner",
    "Finding",
    "JudgeResult",
    "JudgeRunner",
    "ModuleProxies",
    "ModuleReview",
    "Polarity",
    "QuotaReader",
    "QuotaUsage",
    "ReviewConfig",
    "ReviewRunSummary",
    "Rubric",
    "SpendEntry",
    "SubprocessCommandRunner",
    "TokenUsage",
    "compute_prompt_hash",
    "load_default_rubric",
    "load_rubric",
    "run_review_pipeline",
]
