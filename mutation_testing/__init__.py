"""Advisory nightly rotating mutation testing pipeline (Phase 3a).

User docs:
    Execute nightly mutation runs via `python3 -m mutation_testing run --repo-dir . --history-dir <dir>`
    or inspect the prioritized rotation queue via `python3 -m mutation_testing plan`.

Maintainer docs:
    Public facade for the Band-2 stdlib-only `mutation_testing` package. Never
    imports `mutation_testing.cli` so the internal module DAG stays strictly one-way.
"""
from __future__ import annotations

from mutation_testing.boundaries import (
    CosmicRayMutationRunner, ModuleMutationOutcome, ModuleMutationRequest,
    MutationRunner, MutationRunnerError, MutationToolInfo,
)
from mutation_testing.models import (
    DEFAULT_PER_MUTANT_TIMEOUT_SECONDS, DEFAULT_STALE_DAYS, DEFAULT_TARGET_PACKAGES,
    DEFAULT_TIME_BUDGET_MINUTES, MAX_SURVIVORS_PER_MODULE, DiscoveredTarget,
    ModuleMutationRecord, MutationCacheKey, SurvivingMutant, compute_mutation_score, validate_git_sha,
)
from mutation_testing.pipeline import (
    MutationConfig, MutationRunSummary, compute_rotation_plan, run_mutation_pipeline,
)
from mutation_testing.scheduler import RotationPlan, ScheduledModule, SkippedModule, plan_rotation
from mutation_testing.snapshot_builder import (
    DEFAULT_MUTATION_FRESHNESS_SECONDS, build_mutation_snapshot, load_existing_records,
)

__all__ = [
    "CosmicRayMutationRunner", "DEFAULT_MUTATION_FRESHNESS_SECONDS",
    "DEFAULT_PER_MUTANT_TIMEOUT_SECONDS", "DEFAULT_STALE_DAYS", "DEFAULT_TARGET_PACKAGES",
    "DEFAULT_TIME_BUDGET_MINUTES", "DiscoveredTarget", "MAX_SURVIVORS_PER_MODULE",
    "ModuleMutationOutcome", "ModuleMutationRecord", "ModuleMutationRequest",
    "MutationCacheKey", "MutationConfig", "MutationRunSummary", "MutationRunner",
    "MutationRunnerError", "MutationToolInfo", "RotationPlan", "ScheduledModule",
    "SkippedModule", "SurvivingMutant", "build_mutation_snapshot", "compute_mutation_score",
    "compute_rotation_plan", "load_existing_records", "plan_rotation",
    "run_mutation_pipeline", "validate_git_sha",
]
