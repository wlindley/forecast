"""Staleness x Tornhill hotspot rotation scheduler and content-hash skip logic.

User docs:
    Call `plan_rotation(targets, existing_records, hotspot_ranks, now_utc, ...)`
    to partition modules into a prioritized evaluation queue (`due`) and a
    fresh content-hash cache (`skipped`).

Maintainer docs:
    Depends on `forecast_common.validation` and `mutation_testing.models`.
    Priority tiers: Tier 0 (unmeasured, hotspot order) -> Tier 1 (code/test/tool
    changed, hotspot order) -> Tier 2 (stale/forced, `age_days * (rank + 0.1)`
    so 0-churn modules rotate steadily without starvation).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from forecast_common.validation import require_non_empty_str, require_pos_int

from mutation_testing.models import (
    DEFAULT_STALE_DAYS, DiscoveredTarget, ModuleMutationRecord, MutationCacheKey,
)

_NON_STARVATION_FLOOR = 0.1


@dataclass(frozen=True)
class ScheduledModule:
    """One module scheduled for mutation testing in the current run."""

    target: DiscoveredTarget
    tier: int
    reason: str
    hotspot_rank: float
    age_days: float | None
    priority_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.target.path, "package": self.target.package, "tier": self.tier,
            "reason": self.reason, "hotspotRank": round(self.hotspot_rank, 4),
            "ageDays": round(self.age_days, 2) if self.age_days is not None else None,
            "priorityScore": round(self.priority_score, 4), "sloc": self.target.sloc,
        }


@dataclass(frozen=True)
class SkippedModule:
    """One unchanged fresh module skipped via content-hash caching."""

    target: DiscoveredTarget
    hotspot_rank: float
    age_days: float
    reason: str = "fresh_cache"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.target.path, "package": self.target.package, "reason": self.reason,
            "hotspotRank": round(self.hotspot_rank, 4), "ageDays": round(self.age_days, 2),
        }


@dataclass(frozen=True)
class RotationPlan:
    """Ordered queue of due modules and list of skipped fresh modules."""

    due: tuple[ScheduledModule, ...]
    skipped: tuple[SkippedModule, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dueCount": len(self.due), "skippedCount": len(self.skipped),
            "due": [i.to_dict() for i in self.due], "skipped": [i.to_dict() for i in self.skipped],
        }


def _change_reason(prev: ModuleMutationRecord, target: DiscoveredTarget, tool_version: str) -> str:
    if prev.tool_version != tool_version:
        return "tool_changed"
    return "code_changed" if prev.module_sha256 != target.module_sha256 else "tests_changed"


def _classify_target(
    target: DiscoveredTarget, prev: ModuleMutationRecord | None, rank: float,
    now_utc: datetime, tool_version: str, stale_days: int, force: bool,
) -> ScheduledModule | SkippedModule:
    if prev is None:
        return ScheduledModule(target, 0, "unmeasured", rank, None, rank)
    age_days = max(0.0, (now_utc - prev.evaluated_at).total_seconds() / 86400.0)
    cache_key = MutationCacheKey(target.path, target.module_sha256, target.test_suite_sha256, tool_version)
    if prev.cache_key != cache_key:
        return ScheduledModule(target, 1, _change_reason(prev, target, tool_version), rank, age_days, rank)
    if force or age_days >= float(stale_days):
        reason = "stale" if age_days >= float(stale_days) else "forced"
        return ScheduledModule(target, 2, reason, rank, age_days, age_days * (rank + _NON_STARVATION_FLOOR))
    return SkippedModule(target, rank, age_days)


def plan_rotation(
    targets: Sequence[DiscoveredTarget],
    existing_records: Mapping[str, ModuleMutationRecord],
    hotspot_ranks: Mapping[str, float],
    now_utc: datetime,
    *,
    tool_version: str,
    stale_days: int = DEFAULT_STALE_DAYS,
    force: bool = False,
) -> RotationPlan:
    """Rank due modules by tier + staleness x hotspot score and skip fresh cache hits."""
    require_non_empty_str(tool_version, "tool_version", trimmed=True)
    require_pos_int(stale_days, "stale_days")
    due: list[ScheduledModule] = []
    skipped: list[SkippedModule] = []
    for target in targets:
        rank = max(0.0, float(hotspot_ranks.get(target.path, 0.0)))
        result = _classify_target(target, existing_records.get(target.path), rank, now_utc, tool_version, stale_days, force)
        if isinstance(result, ScheduledModule):
            due.append(result)
        else:
            skipped.append(result)
    due.sort(key=lambda s: (s.tier, -s.priority_score, -(s.age_days or 0.0), -s.hotspot_rank, -s.target.sloc, s.target.path))
    skipped.sort(key=lambda s: s.target.path)
    return RotationPlan(due=tuple(due), skipped=tuple(skipped))
