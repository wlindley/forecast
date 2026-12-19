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
DEFAULT_CODE_REVIEW_STALE_SECONDS = 72 * 3600
DEFAULT_CODE_REVIEW_ERROR_SECONDS = 7 * 24 * 3600
_LEVEL_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5")
_DIM_SHORT_INDEX: dict[str, str] = {
    "d1_module_depth": "d1", "d2_cohesion_stamina": "d2",
    "d3_test_discipline": "d3", "d4_interface_ergonomics": "d4",
}


@dataclass(frozen=True)
class JudgeHealthMetrics:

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
    quota_unavailable: bool = False
    attempted_now: int = 0
    failed_now: int = 0
    last_evaluated_at: str | None = None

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
            "quotaUnavailable": self.quota_unavailable, "monthlySpendUsd": round(self.monthly_spend_usd, 4),
            "attemptedNow": self.attempted_now, "failedNow": self.failed_now,
            "lastEvaluatedAt": self.last_evaluated_at,
        }


def make_judge_health(
    *, active_model_id: str, rubric: Rubric, grounded_citations: int, total_citations: int,
    flip_rate_30d_pct: float | None, audit_comparisons_30d: int, cache_hits: int, cache_misses: int,
    quota: QuotaUsage | None, max_claude_quota_pct: float, quota_capped: bool,
    monthly_spend_usd: float, quota_unavailable: bool = False,
    attempted_now: int = 0, failed_now: int = 0, last_evaluated_at: str | None = None,
) -> JudgeHealthMetrics:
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
        monthly_spend_usd=monthly_spend_usd, quota_unavailable=quota_unavailable,
        attempted_now=attempted_now, failed_now=failed_now, last_evaluated_at=last_evaluated_at,
    )


def _ordinal_median(levels: list[int]) -> int | None:
    if not levels:
        return None
    ordered = sorted(levels)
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


def _zero_eval_status(health: JudgeHealthMetrics, all_failed: bool) -> tuple[SectionStatus, str]:
    if health.quota_unavailable:
        return SectionStatus.ERROR, "quota telemetry unavailable"
    if health.quota_capped:
        return SectionStatus.ERROR, "quota-capped with 0 modules reviewed"
    if all_failed:
        return SectionStatus.ERROR, "judge failed all attempts"
    return SectionStatus.ERROR, "0 modules reviewed"


def _derive_status(
    eligible: int, evaluated: int, pending: int,
    last_evaluated_at: datetime | None, now: datetime, health: JudgeHealthMetrics,
) -> tuple[SectionStatus, str]:
    if eligible == 0:
        return SectionStatus.OK, ""
    all_failed = health.attempted_now > 0 and health.failed_now == health.attempted_now
    if evaluated == 0:
        return _zero_eval_status(health, all_failed)
    if all_failed and not health.quota_capped:
        return SectionStatus.ERROR, "judge failed all attempts"
    if pending == 0:
        return SectionStatus.OK, ""
    age_s = max(0.0, (now - last_evaluated_at).total_seconds()) if last_evaluated_at else 0.0
    if age_s > DEFAULT_CODE_REVIEW_ERROR_SECONDS:
        return SectionStatus.ERROR, f"stale for {round(age_s / 86400.0, 1)}d"
    if age_s > DEFAULT_CODE_REVIEW_STALE_SECONDS:
        return SectionStatus.STALE, f"stale ({round(age_s / 3600.0, 1)}h since last review)"
    if health.quota_unavailable:
        return SectionStatus.STALE, "quota telemetry unavailable"
    if health.quota_capped:
        return SectionStatus.STALE, "quota-capped"
    return SectionStatus.OK, ""


def _format_summary(evaluated: int, eligible: int, rubric: Rubric, health: JudgeHealthMetrics, note: str) -> str:
    grounding = f"{health.citation_grounding_pct:.0f}% grounded" if health.citation_grounding_pct is not None else "0 citations"
    suffix = f" · {note}" if note else ""
    return f"{evaluated}/{eligible} modules reviewed · rubric v{rubric.version} · {grounding}{suffix}"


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


def _build_history_metrics(
    git: GitMetadata, rubric: Rubric, health: JudgeHealthMetrics,
    eligible_count: int, evaluated_count: int, version_tag: str, dim_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "gitShortSha": git.short_sha, "rubricVersion": rubric.version, "modelId": health.active_model_id,
        "versionTag": version_tag, "eligibleModuleCount": eligible_count, "evaluatedModuleCount": evaluated_count,
        "citationGroundingPct": health.citation_grounding_pct, "flipRate30dPct": health.flip_rate_30d_pct,
        "cacheHitRatePct": health.cache_hit_rate_pct, "monthlySpendUsd": round(health.monthly_spend_usd, 4),
        **dim_metrics,
    }


def build_code_review_snapshot(
    *, repository: str, git: GitMetadata, generated_at: datetime, rubric: Rubric,
    eligible_count: int, reviews: Sequence[ModuleReview], history: Sequence[HistoryPoint], health: JudgeHealthMetrics,
) -> tuple[SectionSnapshot, HistoryPoint]:
    now = require_utc(generated_at, "generated_at")
    ordered = sorted(reviews, key=lambda r: (-r.hotspot_rank, -r.sloc, r.path))
    last_eval = max((r.evaluated_at for r in ordered), default=None)
    pending = max(0, eligible_count - len(ordered))
    status, note = _derive_status(eligible_count, len(ordered), pending, last_eval, now, health)
    dim_summaries, dim_metrics = _aggregate_dimensions(rubric, ordered, _baseline_30d_point(history, now))
    version_tag = f"r{rubric.version}@{health.active_model_id}"
    hist_metrics = _build_history_metrics(git, rubric, health, eligible_count, len(ordered), version_tag, dim_metrics)
    health_dict = health.to_dict()
    if health_dict["lastEvaluatedAt"] is None and last_eval is not None:
        health_dict["lastEvaluatedAt"] = format_iso_utc(last_eval)
    payload: dict[str, Any] = {
        "repository": repository, "evaluatedSha": git.sha, "rubricVersion": rubric.version,
        "rubricHash": rubric.short_hash, "activeModelId": health.active_model_id, "versionTag": version_tag,
        "coverage": {"eligibleModuleCount": eligible_count, "evaluatedModuleCount": len(ordered), "pendingModuleCount": pending},
        "dimensions": dim_summaries, "modules": [r.to_dict() for r in ordered], "judgeHealth": health_dict,
    }
    point = HistoryPoint(f"{format_iso_utc(now)}-{git.short_sha}-review", now, hist_metrics)
    snap = SectionSnapshot(
        "code_review", SectionCategory.QUALITY, "Qualitative Code Review", now, status,
        _format_summary(len(ordered), eligible_count, rubric, health, note), payload,
        tuple((*history, point)), DEFAULT_CODE_REVIEW_FRESHNESS_SECONDS,
    )
    return snap, point
