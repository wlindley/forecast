"""Pure snapshot and compact history-point builder for `code_review`.

User docs:
    Call `build_code_review_snapshot(...)` to aggregate module reviews, level
    distributions, 30-day deltas, and judge-health telemetry into a
    `status_page.SectionSnapshot` and `HistoryPoint`.

Maintainer docs:
    Depends on `code_review.models`, `code_review.rubrics`, `forecast_common`,
    and `status_page` (public facade). Intentionally emits ordinal 1–5 anchor
    levels and distributions only—never a single composite numeric score.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from code_review.models import DIMENSION_IDS, ModuleReview
from code_review.rubrics import DimensionRubric, Rubric
from code_review.telemetry import QuotaUsage
from forecast_common.clock import format_iso_utc, require_utc
from status_page import GitMetadata, HistoryPoint, SectionCategory, SectionSnapshot, SectionStatus

DEFAULT_CODE_REVIEW_FRESHNESS_SECONDS = 48 * 3600
_LEVEL_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5")
_DIM_SHORT_INDEX: dict[str, str] = {
    "d1_module_depth": "d1", "d2_cohesion_stamina": "d2",
    "d3_test_discipline": "d3", "d4_interface_ergonomics": "d4",
}


@dataclass(frozen=True)
class JudgeHealthMetrics:
    """Operational telemetry published in `payload.judgeHealth`."""

    active_model_id: str
    rubric_version: str
    rubric_hash: str
    citation_grounding_pct: float | None
    grounded_citations: int
    total_citations: int
    flip_rate_30d_pct: float | None
    audit_comparisons_30d: int
    cache_hit_rate_pct: float | None
    cache_hits: int
    cache_misses: int
    claude_weekly_used_pct: float | None
    claude_five_hour_used_pct: float | None
    max_claude_quota_pct: float
    quota_capped: bool
    monthly_spend_usd: float
    monthly_budget_usd: float
    budget_capped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "activeModelId": self.active_model_id, "rubricVersion": self.rubric_version,
            "rubricHash": self.rubric_hash, "citationGroundingPct": self.citation_grounding_pct,
            "groundedCitations": self.grounded_citations, "totalCitations": self.total_citations,
            "flipRate30dPct": self.flip_rate_30d_pct, "auditComparisons30d": self.audit_comparisons_30d,
            "cacheHitRatePct": self.cache_hit_rate_pct, "cacheHits": self.cache_hits, "cacheMisses": self.cache_misses,
            "claudeWeeklyUsedPct": self.claude_weekly_used_pct,
            "claudeFiveHourUsedPct": self.claude_five_hour_used_pct,
            "maxClaudeQuotaPct": self.max_claude_quota_pct, "quotaCapped": self.quota_capped,
            "monthlySpendUsd": round(self.monthly_spend_usd, 4), "monthlyBudgetUsd": self.monthly_budget_usd,
            "budgetCapped": self.budget_capped,
        }


def make_judge_health(
    *, active_model_id: str, rubric: Rubric, grounded_citations: int, total_citations: int,
    flip_rate_30d_pct: float | None, audit_comparisons_30d: int, cache_hits: int, cache_misses: int,
    quota: QuotaUsage | None, max_claude_quota_pct: float, quota_capped: bool,
    monthly_spend_usd: float, monthly_budget_usd: float, budget_capped: bool,
) -> JudgeHealthMetrics:
    """Compute derived percentages and build a `JudgeHealthMetrics` snapshot."""
    g_pct = round((grounded_citations / total_citations) * 100.0, 1) if total_citations else None
    total_units = cache_hits + cache_misses
    hit_pct = round((cache_hits / total_units) * 100.0, 1) if total_units else None
    return JudgeHealthMetrics(
        active_model_id=active_model_id, rubric_version=rubric.version, rubric_hash=rubric.short_hash,
        citation_grounding_pct=g_pct, grounded_citations=grounded_citations, total_citations=total_citations,
        flip_rate_30d_pct=flip_rate_30d_pct, audit_comparisons_30d=audit_comparisons_30d,
        cache_hit_rate_pct=hit_pct, cache_hits=cache_hits, cache_misses=cache_misses,
        claude_weekly_used_pct=quota.claude_weekly_used_pct if quota else None,
        claude_five_hour_used_pct=quota.claude_five_hour_used_pct if quota else None,
        max_claude_quota_pct=max_claude_quota_pct, quota_capped=quota_capped,
        monthly_spend_usd=monthly_spend_usd, monthly_budget_usd=monthly_budget_usd, budget_capped=budget_capped,
    )


def _ordinal_median(levels: list[int]) -> int | None:
    if not levels:
        return None
    ordered = sorted(levels)
    # Lower-middle ordinal integer so medians always map directly to an anchor label.
    return ordered[(len(ordered) - 1) // 2]


def _baseline_30d_point(history: Sequence[HistoryPoint], now_utc: datetime) -> HistoryPoint | None:
    if not history:
        return None
    cutoff = now_utc - timedelta(days=30)
    older = [pt for pt in history if pt.timestamp <= cutoff]
    return older[-1] if older else history[0]


def _dimension_summary(
    dim: DimensionRubric, reviews: Sequence[ModuleReview], baseline: HistoryPoint | None
) -> tuple[dict[str, Any], int | None, list[int]]:
    dist = {k: 0 for k in _LEVEL_KEYS}
    levels: list[int] = []
    for rev in reviews:
        lvl = rev.scores[dim.id].level
        if lvl is not None:
            levels.append(lvl)
            dist[str(lvl)] += 1
    med = _ordinal_median(levels)
    dist_list = [dist[k] for k in _LEVEL_KEYS]
    prefix = _DIM_SHORT_INDEX[dim.id]
    dist_delta: dict[str, int] | None = None
    med_delta: int | None = None
    if baseline is not None:
        base_dist = baseline.metrics.get(f"{prefix}Dist")
        if isinstance(base_dist, (list, tuple)) and len(base_dist) == 5 and all(isinstance(x, int) and not isinstance(x, bool) for x in base_dist):
            dist_delta = {k: dist_list[i] - base_dist[i] for i, k in enumerate(_LEVEL_KEYS)}
        base_med = baseline.metrics.get(f"{prefix}Median")
        if isinstance(base_med, int) and not isinstance(base_med, bool) and med is not None:
            med_delta = med - base_med
    summary = {
        **dim.to_metadata_dict(),
        "distribution": dist, "distributionDelta30d": dist_delta,
        "medianLevel": med, "medianLabel": dim.label_for(med) if med is not None else "Pending",
        "medianDelta30d": med_delta,
    }
    return summary, med, dist_list


def _format_summary(evaluated: int, eligible: int, rubric: Rubric, health: JudgeHealthMetrics) -> str:
    cap_note = " · quota-capped" if health.quota_capped else (" · budget-capped" if health.budget_capped else "")
    grounding = f"{health.citation_grounding_pct:.0f}% grounded" if health.citation_grounding_pct is not None else "0 citations"
    return f"{evaluated}/{eligible} modules reviewed · rubric v{rubric.version} · {grounding}{cap_note}"


def _aggregate_dimensions(
    rubric: Rubric, ordered: Sequence[ModuleReview], baseline: HistoryPoint | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dim_summaries: list[dict[str, Any]] = []
    dim_metrics: dict[str, Any] = {}
    for dim_id in DIMENSION_IDS:
        summary, med, dist_list = _dimension_summary(rubric.dimension(dim_id), ordered, baseline)
        dim_summaries.append(summary)
        prefix = _DIM_SHORT_INDEX[dim_id]
        dim_metrics[f"{prefix}Median"] = med
        dim_metrics[f"{prefix}Dist"] = dist_list
    return dim_summaries, dim_metrics


def build_code_review_snapshot(
    *, repository: str, git: GitMetadata, generated_at: datetime, rubric: Rubric,
    eligible_count: int, reviews: Sequence[ModuleReview], history: Sequence[HistoryPoint], health: JudgeHealthMetrics,
) -> tuple[SectionSnapshot, HistoryPoint]:
    """Assemble the `code_review` `SectionSnapshot` and compact `HistoryPoint`."""
    now = require_utc(generated_at, "generated_at")
    ordered = sorted(reviews, key=lambda r: (-r.hotspot_rank, -r.sloc, r.path))
    dim_summaries, dim_metrics = _aggregate_dimensions(rubric, ordered, _baseline_30d_point(history, now))
    version_tag = f"r{rubric.version}@{health.active_model_id}"
    hist_metrics: dict[str, Any] = {
        "gitShortSha": git.short_sha, "rubricVersion": rubric.version, "modelId": health.active_model_id,
        "versionTag": version_tag, "eligibleModuleCount": eligible_count, "evaluatedModuleCount": len(ordered),
        "citationGroundingPct": health.citation_grounding_pct, "flipRate30dPct": health.flip_rate_30d_pct,
        "cacheHitRatePct": health.cache_hit_rate_pct, "monthlySpendUsd": round(health.monthly_spend_usd, 4),
        **dim_metrics,
    }
    payload: dict[str, Any] = {
        "repository": repository, "evaluatedSha": git.sha, "rubricVersion": rubric.version,
        "rubricHash": rubric.short_hash, "activeModelId": health.active_model_id, "versionTag": version_tag,
        "coverage": {"eligibleModuleCount": eligible_count, "evaluatedModuleCount": len(ordered), "pendingModuleCount": max(0, eligible_count - len(ordered))},
        "dimensions": dim_summaries, "modules": [r.to_dict() for r in ordered], "judgeHealth": health.to_dict(),
    }
    point = HistoryPoint(f"{format_iso_utc(now)}-{git.short_sha}-review", now, hist_metrics)
    snap = SectionSnapshot(
        "code_review", SectionCategory.QUALITY, "Qualitative Code Review", now, SectionStatus.OK,
        _format_summary(len(ordered), eligible_count, rubric, health), payload,
        tuple((*history, point)), DEFAULT_CODE_REVIEW_FRESHNESS_SECONDS,
    )
    return snap, point
