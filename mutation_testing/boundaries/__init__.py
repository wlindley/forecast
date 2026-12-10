"""External tool boundaries for `mutation_testing`.

User docs:
    Import `MutationRunner`, `CosmicRayMutationRunner`, `MutationToolInfo`,
    `ModuleMutationRequest`, `ModuleMutationOutcome`, and `MutationRunnerError`
    from `mutation_testing`.

Maintainer docs:
    Isolates external mutation execution behind `MutationRunner(ABC)` so unit
    tests use hand-written fakes with zero external tool dependencies.
"""
from __future__ import annotations

from status_page import GitHistoryReader, GitReader

from mutation_testing.boundaries.cosmic_ray import (
    CosmicRayMutationRunner, parse_cosmic_ray_dump, render_cosmic_ray_toml,
)
from mutation_testing.boundaries.runner import (
    ModuleMutationOutcome, ModuleMutationRequest, MutationRunner, MutationRunnerError, MutationToolInfo,
)

__all__ = [
    "CosmicRayMutationRunner", "GitHistoryReader", "GitReader",
    "ModuleMutationOutcome", "ModuleMutationRequest",
    "MutationRunner", "MutationRunnerError", "MutationToolInfo",
    "parse_cosmic_ray_dump", "render_cosmic_ray_toml",
]
