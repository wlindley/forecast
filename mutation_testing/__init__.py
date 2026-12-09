"""Advisory nightly rotating mutation testing pipeline (Phase 3a).

User docs:
    Execute nightly mutation runs via `python3 -m mutation_testing run --repo-dir . --history-dir <dir>`
    or inspect the prioritized rotation queue via `python3 -m mutation_testing plan`.

Maintainer docs:
    Public facade for the Band-2 stdlib-only `mutation_testing` package. Never
    imports `mutation_testing.cli` so the internal module DAG stays strictly one-way.
"""
from __future__ import annotations

from mutation_testing.models import (
    DEFAULT_PER_MUTANT_TIMEOUT_SECONDS, DEFAULT_STALE_DAYS, DEFAULT_TARGET_PACKAGES,
    DEFAULT_TIME_BUDGET_MINUTES, MAX_SURVIVORS_PER_MODULE, DiscoveredTarget,
    ModuleMutationRecord, MutationCacheKey, SurvivingMutant, compute_mutation_score, validate_git_sha,
)

__all__ = [
    "DEFAULT_PER_MUTANT_TIMEOUT_SECONDS", "DEFAULT_STALE_DAYS", "DEFAULT_TARGET_PACKAGES",
    "DEFAULT_TIME_BUDGET_MINUTES", "DiscoveredTarget", "MAX_SURVIVORS_PER_MODULE",
    "ModuleMutationRecord", "MutationCacheKey", "SurvivingMutant",
    "compute_mutation_score", "validate_git_sha",
]
