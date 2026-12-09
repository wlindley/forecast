"""Assemble `SectionSnapshot` and `HistoryPoint` payloads for `snapshots/mutation/`.

User docs:
    Call `build_mutation_snapshot(...)` to construct the canonical `mutation`
    `SectionSnapshot` and compact `HistoryPoint` persisted by
    `FileSystemHistoryStore` and read by `CodeQualityCollector`.

Maintainer docs:
    Depends on `forecast_common.clock`, `status_page` public facade,
    `mutation_testing.boundaries.runner`, and `mutation_testing.models`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from forecast_common.clock import format_iso_utc
from status_page import (
    GitMetadata,
    HistoryPoint,
    SectionCategory,
    SectionSnapshot,
    SectionStatus,
)

from mutation_testing.boundaries.runner import MutationToolInfo
from mutation_testing.models import ModuleMutationRecord, compute_mutation_score

DEFAULT_MUTATION_FRESHNESS_SECONDS = 48 * 3600


def load_existing_records(snapshot: SectionSnapshot | None) -> dict[str, ModuleMutationRecord]:
    """Decode cached `ModuleMutationRecord`s from a prior `mutation` snapshot."""
    if snapshot is None:
        return {}
    raw_modules = snapshot.payload.get("modules")
    if not isinstance(raw_modules, (list, tuple)):
        return {}
    records: dict[str, ModuleMutationRecord] = {}
    for item in raw_modules:
        if not isinstance(item, Mapping):
            continue
        try:
            rec = ModuleMutationRecord.from_dict(item)
        except (KeyError, TypeError, ValueError):
            continue
        records[rec.path] = rec
    return records


def _format_summary(
    overall: float | None, measured: int, eligible: int, survived: int, tool: MutationToolInfo
) -> str:
    score_txt = f"{overall:.1f}% mutation score" if overall is not None else "no mutants evaluated"
    return f"{score_txt} · {measured}/{eligible} modules · {survived} survivors · {tool.tool_name} {tool.tool_version}"


def _sort_records(records: Sequence[ModuleMutationRecord]) -> list[ModuleMutationRecord]:
    return sorted(
        records,
        key=lambda r: (r.mutation_score_pct if r.mutation_score_pct is not None else 101.0, -r.survived, r.path),
    )


def _aggregate_counts(ordered: Sequence[ModuleMutationRecord]) -> tuple[int, int, int, int, float | None]:
    killed = sum(r.killed for r in ordered)
    survived = sum(r.survived for r in ordered)
    timeout = sum(r.timeout for r in ordered)
    return killed, survived, timeout, killed + survived + timeout, compute_mutation_score(killed, survived, timeout)


def build_mutation_snapshot(
    *, repository: str, git: GitMetadata, generated_at: datetime, tool_info: MutationToolInfo,
    records: Sequence[ModuleMutationRecord], eligible_module_count: int, modules_evaluated_now: int,
    modules_skipped_fresh: int, elapsed_seconds: float, time_budget_seconds: int,
    time_budget_reached: bool, history: Sequence[HistoryPoint],
) -> tuple[SectionSnapshot, HistoryPoint]:
    """Build the persisted `mutation` `SectionSnapshot` and `HistoryPoint`."""
    ordered = _sort_records(records)
    killed, survived, timeout, total_mutants, overall = _aggregate_counts(ordered)
    common: dict[str, Any] = {
        "toolName": tool_info.tool_name, "toolVersion": tool_info.tool_version,
        "eligibleModuleCount": eligible_module_count, "measuredModuleCount": len(ordered),
        "modulesEvaluatedNow": modules_evaluated_now, "totalMutants": total_mutants,
        "totalKilled": killed, "totalSurvived": survived, "totalTimeout": timeout,
        "overallMutationScorePct": overall, "elapsedSeconds": round(elapsed_seconds, 2),
        "timeBudgetReached": time_budget_reached,
    }
    payload: dict[str, Any] = {
        "repository": repository, "evaluatedSha": git.sha,
        "modulesSkippedFresh": modules_skipped_fresh, "timeBudgetSeconds": time_budget_seconds,
        **common, "modules": [r.to_dict() for r in ordered],
    }
    summary = _format_summary(overall, len(ordered), eligible_module_count, survived, tool_info)
    snap = SectionSnapshot(
        "mutation", SectionCategory.QUALITY, "Mutation Testing", generated_at,
        SectionStatus.OK, summary, payload, tuple(history), DEFAULT_MUTATION_FRESHNESS_SECONDS,
    )
    point = HistoryPoint(f"{format_iso_utc(generated_at)}-{git.short_sha}-mutation", generated_at, {"gitShortSha": git.short_sha, **common})
    return snap, point
