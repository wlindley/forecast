"""Single-unit two-call judge evaluation, grounding retry, cap guards, and audit diffing.

User docs:
    Internal orchestration helper used by `code_review.pipeline` to run Call A
    (D1/D2/D4) and Call B (D3) with 1-retry quote grounding, Claude quota (<75%)
    and monthly USD caps, and flip-rate comparison.

Maintainer docs:
    Depends on `code_review.{boundaries,cache,context_extractor,models,pricing,
    prompts,rubrics,telemetry,validator}`. Never leaks deterministic proxies
    into judge prompts; attaches precomputed `ModuleProxies` only after scoring.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from code_review.boundaries import JudgeRunner, QuotaReader
from code_review.cache import CachedEvaluation, ReviewCacheState
from code_review.context_extractor import ReviewUnitContext
from code_review.models import (
    DIMENSION_IDS,
    STRUCTURE_DIMENSIONS,
    TEST_DIMENSIONS,
    DimensionScore,
    ModuleProxies,
    ModuleReview,
)
from code_review.pricing import estimate_usd
from code_review.prompts import (
    build_call_a_prompt,
    build_call_b_prompt,
    build_retry_prompt,
    schema_for_dimensions,
)
from code_review.rubrics import Rubric
from code_review.telemetry import AuditRecord, QuotaUsage, SpendEntry
from code_review.validator import ValidationOutcome, validate_judge_output
from status_page import GitMetadata, HotspotEntry


@dataclass
class RunLedger:
    """Mutable per-run accumulator converted into immutable cache/health snapshots at finish."""

    entries: dict[str, CachedEvaluation]
    audits: list[AuditRecord]
    spend: list[SpendEntry]
    grounded_citations: int
    total_citations: int
    last_quota: QuotaUsage | None = None
    quota_capped: bool = False
    budget_capped: bool = False

    def monthly_spend(self, now_utc: datetime) -> float:
        return round(
            sum(s.estimated_usd for s in self.spend if s.timestamp.year == now_utc.year and s.timestamp.month == now_utc.month),
            4,
        )

    def to_cache_state(self, now_utc: datetime) -> ReviewCacheState:
        return ReviewCacheState(
            entries=self.entries, audits=tuple(self.audits), spend=tuple(self.spend),
            grounded_citations=self.grounded_citations, total_citations=self.total_citations,
        ).pruned(now_utc)


def check_caps(
    max_claude_quota_pct: float,
    monthly_budget_usd: float,
    quota_reader: QuotaReader,
    ledger: RunLedger,
    now_utc: datetime,
) -> bool:
    """Return True and mark ledger capped when live Claude quota or monthly USD cap is reached."""
    quota = quota_reader.read_quota()
    if quota is not None:
        ledger.last_quota = quota
        if quota.exceeds_claude_limit(max_claude_quota_pct):
            ledger.quota_capped = True
            return True
    if monthly_budget_usd > 0 and ledger.monthly_spend(now_utc) >= monthly_budget_usd:
        ledger.budget_capped = True
        return True
    return False


def _try_ground_once(
    judge: JudgeRunner,
    prompt: str,
    schema: Mapping[str, Any],
    dim_ids: Sequence[str],
    rubric: Rubric,
    allowed_sources: Mapping[str, str],
    ledger: RunLedger,
    now_utc: datetime,
) -> tuple[ValidationOutcome | None, str | None, list[str]]:
    res = judge.evaluate(prompt, schema)
    ledger.spend.append(SpendEntry(
        now_utc, res.model_id, res.usage.input_tokens, res.usage.output_tokens, estimate_usd(res.model_id, res.usage)
    ))
    if not res.ok or res.payload is None:
        return None, res.model_id, []
    try:
        outcome = validate_judge_output(res.payload, dim_ids, rubric, allowed_sources)
    except ValueError as exc:
        return None, res.model_id, [str(exc)]
    return outcome, res.model_id, list(outcome.errors)


def invoke_and_ground(
    judge: JudgeRunner,
    base_prompt: str,
    dim_ids: Sequence[str],
    rubric: Rubric,
    allowed_sources: Mapping[str, str],
    ledger: RunLedger,
    now_utc: datetime,
) -> tuple[ValidationOutcome | None, str | None]:
    """Run one judge call, validate quote grounding, and retry at most once on errors."""
    schema, prompt = schema_for_dimensions(dim_ids), base_prompt
    outcome, model_used, errors = _try_ground_once(judge, prompt, schema, dim_ids, rubric, allowed_sources, ledger, now_utc)
    if errors:
        outcome, model_used, _ = _try_ground_once(
            judge, build_retry_prompt(base_prompt, errors), schema, dim_ids, rubric, allowed_sources, ledger, now_utc
        )
    if outcome is not None:
        ledger.grounded_citations += outcome.grounded_citations
        ledger.total_citations += outcome.total_citations
    return outcome, model_used


def evaluate_unit(
    unit: ReviewUnitContext, rubric: Rubric, judge: JudgeRunner, git: GitMetadata,
    now_utc: datetime, hotspot: HotspotEntry | None, proxies: ModuleProxies, ledger: RunLedger,
) -> ModuleReview | None:
    """Execute Call A (D1/D2/D4) and Call B (D3) for one unit and attach deterministic proxies."""
    out_a, model_a = invoke_and_ground(
        judge, build_call_a_prompt(unit, rubric), STRUCTURE_DIMENSIONS, rubric, unit.allowed_sources_a, ledger, now_utc
    )
    if out_a is None or model_a is None:
        return None
    scores: dict[str, DimensionScore] = dict(out_a.scores)
    if not unit.test_sources:
        scores["d3_test_discipline"] = DimensionScore(level=None, anchor_label="Untested")
    else:
        out_b, _ = invoke_and_ground(
            judge, build_call_b_prompt(unit, rubric), TEST_DIMENSIONS, rubric, unit.allowed_sources_b, ledger, now_utc
        )
        if out_b is None:
            return None
        scores.update(out_b.scores)
    return ModuleReview(
        unit.file.rel_path, unit.file.package, git.sha, now_utc, model_a, rubric.version,
        hotspot.hotspot_rank if hotspot else 0.0, unit.sloc, scores, proxies,
    )


def compare_audit(cached: ModuleReview, audited: ModuleReview) -> tuple[bool, int]:
    """Return `(flipped, max_delta)` comparing cached and audit levels across scored dimensions."""
    deltas = [
        abs(cached.scores[d].level - audited.scores[d].level)  # type: ignore[operator]
        for d in DIMENSION_IDS
        if cached.scores[d].level is not None and audited.scores[d].level is not None
    ]
    max_delta = max(deltas, default=0)
    return max_delta >= 1, max_delta
