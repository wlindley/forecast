"""Nightly anchored qualitative code-review orchestrator.

User docs:
    Call `run_review_pipeline(ReviewConfig(repo_dir=..., history_dir=...))`
    (or `python3 -m code_review run ...`) to evaluate cache misses ordered by
    hotspot rank, run 1 random flip-rate audit unit, enforce Claude quota (<75%)
    and monthly USD caps, and emit a `status_page`-compatible snapshot.

Maintainer docs:
    Depends on `code_review.{boundaries,cache,context_extractor,evaluator,
    models,prompts,proxy_builder,rubrics,snapshot_builder,telemetry}`,
    `forecast_common`, `quality` (public facade), and `status_page` (public
    facade).
"""
from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from code_review.boundaries import AgyJudgeRunner, AgyQuotaReader, FallbackJudgeRunner, JudgeRunner, QuotaReader
from code_review.cache import CachedEvaluation, ReviewCacheState, load_cache, save_cache
from code_review.context_extractor import ReviewUnitContext, discover_review_units
from code_review.evaluator import RunLedger, check_caps, compare_audit, evaluate_unit
from code_review.models import (
    DEFAULT_AUDIT_UNITS, DEFAULT_MAX_CLAUDE_QUOTA_PCT, DEFAULT_MAX_UNITS, DEFAULT_MIN_MODULE_SLOC,
    DEFAULT_MODEL_CHAIN, DEFAULT_MONTHLY_BUDGET_USD, CacheKey, ModuleProxies, ModuleReview,
)
from code_review.prompts import compute_prompt_hash
from code_review.proxy_builder import build_module_proxies
from code_review.rubrics import Rubric, load_default_rubric
from code_review.snapshot_builder import build_code_review_snapshot, make_judge_health
from code_review.telemetry import AuditRecord
from forecast_common.clock import Clock, SystemClock
from quality import default_contract_paths, discover_repo, load_layer_contract, run_quality_analysis
from status_page import (
    FileSystemHistoryStore, GitHistoryReader, GitMetadata, GitReader, HistoryPoint, HotspotEntry,
    SectionSnapshot, SubprocessGitHistoryReader, SubprocessGitReader, compute_hotspots,
)

_HOTSPOT_WINDOW_DAYS = 90


@dataclass(frozen=True)
class ReviewConfig:
    """Runtime configuration for one nightly qualitative code-review execution."""
    repo_dir: Path
    history_dir: Path
    repository: str = "wlindley/forecast"
    model_chain: tuple[str, ...] = DEFAULT_MODEL_CHAIN
    min_sloc: int = DEFAULT_MIN_MODULE_SLOC
    max_units: int = DEFAULT_MAX_UNITS
    audit_units: int = DEFAULT_AUDIT_UNITS
    max_claude_quota_pct: float = DEFAULT_MAX_CLAUDE_QUOTA_PCT
    monthly_budget_usd: float = DEFAULT_MONTHLY_BUDGET_USD
    write_history: bool = True

@dataclass(frozen=True)
class ReviewRunSummary:
    """Structured outcome returned by `run_review_pipeline`."""
    snapshot: SectionSnapshot
    history_point: HistoryPoint
    evaluated_now: int
    audited_now: int
    cache_hits: int
    cache_misses: int
    quota_capped: bool
    budget_capped: bool

def _load_branch_coverage(history_dir: Path) -> dict[str, float]:
    cq_path = Path(history_dir) / "snapshots" / "code_quality" / "latest.json"
    if not cq_path.is_file():
        return {}
    try:
        entries = json.loads(cq_path.read_text(encoding="utf-8")).get("payload", {}).get("hotspots", {}).get("entries", [])
    except (OSError, ValueError, AttributeError):
        return {}
    return {str(e["path"]): float(e["branchCoveragePct"]) for e in entries if isinstance(e, Mapping) and isinstance(e.get("path"), str) and isinstance(e.get("branchCoveragePct"), (int, float))}

def _discover_inputs(config: ReviewConfig, now_utc: datetime, git_history_reader: GitHistoryReader) -> tuple[tuple[ReviewUnitContext, ...], dict[str, HotspotEntry], dict[str, ModuleProxies]]:
    layers_path, allowlist_path = default_contract_paths(config.repo_dir)
    contract = load_layer_contract(layers_path)
    repo = discover_repo(config.repo_dir, contract)
    report = run_quality_analysis(config.repo_dir, layers_path=layers_path, allowlist_path=allowlist_path)
    units = discover_review_units(repo, report, min_sloc=config.min_sloc)
    git_hist = git_history_reader.read_history(config.repo_dir, now_utc - timedelta(days=_HOTSPOT_WINDOW_DAYS))
    cov_by_path = _load_branch_coverage(config.history_dir)
    pkg_roots = tuple((p.name, p.root) for p in contract.packages)
    hs_summary = compute_hotspots(config.repo_dir, git_hist, now_utc, package_roots=pkg_roots, coverage_by_path=cov_by_path, limit=10_000)
    hotspots = {e.path: e for e in hs_summary.entries}
    proxies = {u.file.rel_path: build_module_proxies(u, report, hotspots.get(u.file.rel_path), cov_by_path.get(u.file.rel_path)) for u in units}
    return units, hotspots, proxies

def _partition_cache(
    units: Sequence[ReviewUnitContext], cache: ReviewCacheState, hotspots: Mapping[str, HotspotEntry],
    proxies: Mapping[str, ModuleProxies], rubric_version: str, prompt_hash: str, primary_model: str,
) -> tuple[dict[str, ModuleReview], list[ReviewUnitContext], list[ReviewUnitContext]]:
    published, hits, misses = {}, [], []
    for unit in units:
        key = CacheKey(unit.unit_hash, unit.callers_hash, rubric_version, prompt_hash, primary_model)
        cached = cache.lookup(unit.file.rel_path, key)
        if cached is not None:
            hs = hotspots.get(unit.file.rel_path)
            published[unit.file.rel_path] = replace(cached, hotspot_rank=hs.hotspot_rank if hs else 0.0, sloc=unit.sloc, proxies=proxies[unit.file.rel_path])
            hits.append(unit)
        else:
            misses.append(unit)
    misses.sort(key=lambda u: (-(hotspots[u.file.rel_path].hotspot_rank if u.file.rel_path in hotspots else 0.0), -u.sloc, u.file.rel_path))
    return published, hits, misses

def _score_misses(
    misses: Sequence[ReviewUnitContext], config: ReviewConfig, rubric: Rubric, prompt_hash: str,
    judge: JudgeRunner, quota_reader: QuotaReader, git: GitMetadata, now_utc: datetime,
    hotspots: Mapping[str, HotspotEntry], proxies: Mapping[str, ModuleProxies],
    ledger: RunLedger, published: dict[str, ModuleReview],
) -> int:
    evaluated = 0
    for unit in misses[: max(0, config.max_units)]:
        if check_caps(config.max_claude_quota_pct, config.monthly_budget_usd, quota_reader, ledger, now_utc):
            break
        rev = evaluate_unit(unit, rubric, judge, git, now_utc, hotspots.get(unit.file.rel_path), proxies[unit.file.rel_path], ledger)
        if rev is not None:
            ledger.entries[unit.file.rel_path] = CachedEvaluation(CacheKey(unit.unit_hash, unit.callers_hash, rubric.version, prompt_hash, rev.model_id), rev)
            published[unit.file.rel_path] = rev
            evaluated += 1
    return evaluated

def _run_audits(
    hits: Sequence[ReviewUnitContext], config: ReviewConfig, rubric: Rubric,
    judge: JudgeRunner, quota_reader: QuotaReader, git: GitMetadata, now_utc: datetime,
    hotspots: Mapping[str, HotspotEntry], proxies: Mapping[str, ModuleProxies],
    ledger: RunLedger, published: Mapping[str, ModuleReview], rng: random.Random | None,
) -> int:
    if ledger.quota_capped or ledger.budget_capped or not hits or config.audit_units <= 0:
        return 0
    audited_count = 0
    for unit in (rng or random.Random()).sample(list(hits), k=min(config.audit_units, len(hits))):
        if check_caps(config.max_claude_quota_pct, config.monthly_budget_usd, quota_reader, ledger, now_utc):
            break
        audited = evaluate_unit(unit, rubric, judge, git, now_utc, hotspots.get(unit.file.rel_path), proxies[unit.file.rel_path], ledger)
        if audited is not None:
            flipped, delta = compare_audit(published[unit.file.rel_path], audited)
            ledger.audits.append(AuditRecord(now_utc, unit.file.rel_path, audited.model_id, rubric.version, flipped, delta))
            audited_count += 1
    return audited_count


def _finalize_snapshot(
    config: ReviewConfig, git: GitMetadata, now_utc: datetime, rubric: Rubric,
    eligible_count: int, published: Mapping[str, ModuleReview], hits_n: int, misses_n: int,
    ledger: RunLedger, cache_path: Path,
) -> tuple[SectionSnapshot, HistoryPoint]:
    final_cache, store = ledger.to_cache_state(now_utc), FileSystemHistoryStore(config.history_dir)
    flip_pct, audits_30d = final_cache.flip_rate_30d(now_utc)
    health = make_judge_health(
        active_model_id=config.model_chain[0], rubric=rubric,
        grounded_citations=final_cache.grounded_citations, total_citations=final_cache.total_citations,
        flip_rate_30d_pct=flip_pct, audit_comparisons_30d=audits_30d, cache_hits=hits_n, cache_misses=misses_n,
        quota=ledger.last_quota, max_claude_quota_pct=config.max_claude_quota_pct, quota_capped=ledger.quota_capped,
        monthly_spend_usd=final_cache.monthly_spend_usd(now_utc), monthly_budget_usd=config.monthly_budget_usd,
        budget_capped=ledger.budget_capped,
    )
    snap, point = build_code_review_snapshot(
        repository=config.repository, git=git, generated_at=now_utc, rubric=rubric,
        eligible_count=eligible_count, reviews=list(published.values()), history=store.load_history("code_review"), health=health,
    )
    if config.write_history:
        save_cache(cache_path, final_cache)
        store.save_latest(snap)
        store.append_history("code_review", point)
        store.write_meta(now_utc)
    return snap, point


def run_review_pipeline(
    config: ReviewConfig, *, judge: JudgeRunner | None = None, quota_reader: QuotaReader | None = None,
    clock: Clock | None = None, git_reader: GitReader | None = None,
    git_history_reader: GitHistoryReader | None = None, rng: random.Random | None = None,
) -> ReviewRunSummary:
    """Execute one nightly anchored qualitative review pass and publish snapshot/cache."""
    now_utc, git = (clock or SystemClock()).now_utc(), (git_reader or SubprocessGitReader()).read_head(config.repo_dir)
    rubric = load_default_rubric()
    prompt_hash = compute_prompt_hash(rubric)
    active_judge: JudgeRunner = judge or FallbackJudgeRunner(AgyJudgeRunner(), config.model_chain)
    active_quota: QuotaReader = quota_reader or AgyQuotaReader()
    units, hotspots, proxies = _discover_inputs(config, now_utc, git_history_reader or SubprocessGitHistoryReader())
    cache_path = Path(config.history_dir) / "snapshots" / "code_review" / "cache.json"
    cache = load_cache(cache_path)
    ledger = RunLedger(dict(cache.entries), list(cache.audits), list(cache.spend), cache.grounded_citations, cache.total_citations)
    published, hits, misses = _partition_cache(units, cache, hotspots, proxies, rubric.version, prompt_hash, config.model_chain[0])
    evaluated = _score_misses(misses, config, rubric, prompt_hash, active_judge, active_quota, git, now_utc, hotspots, proxies, ledger, published)
    audited = _run_audits(hits, config, rubric, active_judge, active_quota, git, now_utc, hotspots, proxies, ledger, published, rng)
    if ledger.last_quota is None:
        ledger.last_quota = active_quota.read_quota()
    snap, point = _finalize_snapshot(config, git, now_utc, rubric, len(units), published, len(hits), len(misses), ledger, cache_path)
    return ReviewRunSummary(snap, point, evaluated, audited, len(hits), len(misses), ledger.quota_capped, ledger.budget_capped)
