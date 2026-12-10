"""End-to-end orchestrator for nightly rotating mutation testing.

User docs:
    Call `run_mutation_pipeline(config, ...)` to discover targets, rank them by
    staleness x Tornhill hotspot score, run mutants within the configured time
    budget, and persist `snapshots/mutation/{latest.json,history.jsonl}`.
    Call `compute_rotation_plan(config, ...)` for dry-run queue inspection.

Maintainer docs:
    Depends on `forecast_common`, `quality`, `status_page` public facades plus
    `mutation_testing.{boundaries,discovery,models,scheduler,snapshot_builder}`.
    Mid-module timeouts discard partial counts and retain prior cached records.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from forecast_common.clock import Clock, SystemClock
from forecast_common.validation import (
    require_finite_float, require_non_empty_str, require_non_neg_int, require_pos_int,
)
from quality import default_contract_paths, load_layer_contract
from status_page import (
    FileSystemHistoryStore, GitHistoryReader, GitReader, HistoryPoint, HistoryStore,
    SectionSnapshot, SubprocessGitHistoryReader, SubprocessGitReader, compute_hotspots,
)

from mutation_testing.boundaries import (
    CosmicRayMutationRunner, ModuleMutationRequest, MutationRunner, MutationToolInfo,
)
from mutation_testing.discovery import discover_mutation_targets
from mutation_testing.models import (
    DEFAULT_PER_MUTANT_TIMEOUT_SECONDS, DEFAULT_STALE_DAYS, DEFAULT_TARGET_PACKAGES,
    DEFAULT_TIME_BUDGET_MINUTES, DiscoveredTarget, ModuleMutationRecord,
)
from mutation_testing.scheduler import RotationPlan, plan_rotation
from mutation_testing.snapshot_builder import build_mutation_snapshot, load_existing_records

_HOTSPOT_WINDOW_DAYS = 90
_ALL_HOTSPOTS_LIMIT = 10_000


@dataclass(frozen=True)
class MutationConfig:
    """Validated runtime configuration for a rotating mutation testing pass."""

    repo_dir: Path
    history_dir: Path
    repository: str = "wlindley/forecast"
    time_budget_minutes: int = DEFAULT_TIME_BUDGET_MINUTES
    max_modules: int = 0
    stale_days: int = DEFAULT_STALE_DAYS
    per_mutant_timeout_seconds: float = DEFAULT_PER_MUTANT_TIMEOUT_SECONDS
    force: bool = False
    write_history: bool = True
    target_packages: tuple[str, ...] = DEFAULT_TARGET_PACKAGES

    def __post_init__(self) -> None:
        require_non_empty_str(self.repository, "repository", trimmed=True)
        require_pos_int(self.time_budget_minutes, "time_budget_minutes")
        require_non_neg_int(self.max_modules, "max_modules")
        require_pos_int(self.stale_days, "stale_days")
        val = require_finite_float(self.per_mutant_timeout_seconds, "per_mutant_timeout_seconds")
        if val <= 0.0:
            raise ValueError(f"per_mutant_timeout_seconds must be > 0, got {val!r}")

    @property
    def time_budget_seconds(self) -> int:
        return self.time_budget_minutes * 60


@dataclass(frozen=True)
class MutationRunSummary:
    """Outcome returned by `run_mutation_pipeline`."""

    snapshot: SectionSnapshot
    history_point: HistoryPoint
    plan: RotationPlan
    modules_evaluated_now: int
    modules_skipped_fresh: int
    elapsed_seconds: float
    time_budget_reached: bool


def _load_plan_inputs(
    config: MutationConfig, *, runner: MutationRunner, now_utc: datetime,
    git_history_reader: GitHistoryReader, history_store: HistoryStore,
) -> tuple[RotationPlan, tuple[DiscoveredTarget, ...], dict[str, ModuleMutationRecord], MutationToolInfo]:
    layers_path, _allowlist = default_contract_paths(config.repo_dir)
    contract = load_layer_contract(layers_path)
    targets = discover_mutation_targets(config.repo_dir, contract, target_packages=config.target_packages)
    pkg_roots = tuple((p.name, p.root) for p in contract.packages)
    git_hist = git_history_reader.read_history(config.repo_dir, now_utc - timedelta(days=_HOTSPOT_WINDOW_DAYS))
    hotspots = compute_hotspots(
        config.repo_dir, git_hist, now_utc, package_roots=pkg_roots,
        coverage_by_path={}, limit=_ALL_HOTSPOTS_LIMIT,
    )
    ranks = {entry.path: entry.hotspot_rank for entry in hotspots.entries}
    existing_all = load_existing_records(history_store.load_latest("mutation"))
    active_paths = {t.path for t in targets}
    existing = {path: rec for path, rec in existing_all.items() if path in active_paths}
    tool = runner.tool_info()
    plan = plan_rotation(
        targets, existing, ranks, now_utc,
        tool_version=tool.version_key, stale_days=config.stale_days, force=config.force,
    )
    return plan, targets, existing, tool


def compute_rotation_plan(
    config: MutationConfig, *, runner: MutationRunner | None = None, clock: Clock | None = None,
    git_history_reader: GitHistoryReader | None = None, history_store: HistoryStore | None = None,
) -> RotationPlan:
    """Compute the prioritized rotation queue without running any mutants."""
    plan, _targets, _existing, _tool = _load_plan_inputs(
        config, runner=runner or CosmicRayMutationRunner(),
        now_utc=(clock or SystemClock()).now_utc(),
        git_history_reader=git_history_reader or SubprocessGitHistoryReader(),
        history_store=history_store or FileSystemHistoryStore(config.history_dir),
    )
    return plan


def _execute_budgeted_queue(
    config: MutationConfig, plan: RotationPlan, records: dict[str, ModuleMutationRecord], *,
    runner: MutationRunner, tool: MutationToolInfo, git_sha: str,
    clock: Clock, monotonic: Callable[[], float], start_t: float,
) -> tuple[int, bool]:
    evaluated_now, budget_reached, budget_s = 0, False, float(config.time_budget_seconds)
    for item in plan.due:
        if config.max_modules > 0 and evaluated_now >= config.max_modules:
            break
        elapsed = max(0.0, monotonic() - start_t)
        if elapsed >= budget_s:
            budget_reached = True
            break
        t = item.target
        req = ModuleMutationRequest(
            config.repo_dir, t.path, t.package, t.test_suite_dir, t.pythonpath_entries,
            config.per_mutant_timeout_seconds, max(1.0, budget_s - elapsed),
        )
        outcome = runner.run_module(req)
        if outcome.timed_out_budget:
            budget_reached = True
            break
        records[t.path] = ModuleMutationRecord(
            t.path, t.package, git_sha, clock.now_utc(), t.module_sha256, t.test_suite_sha256,
            tool.version_key, outcome.killed, outcome.survived, outcome.timeout, outcome.survivors,
        )
        evaluated_now += 1
    return evaluated_now, budget_reached


def _persist_outputs(store: HistoryStore, snap: SectionSnapshot, point: HistoryPoint) -> None:
    store.save_latest(snap)
    store.append_history("mutation", point)
    store.write_meta(snap.generated_at)


def run_mutation_pipeline(
    config: MutationConfig, *, runner: MutationRunner | None = None, clock: Clock | None = None,
    git_reader: GitReader | None = None, git_history_reader: GitHistoryReader | None = None,
    history_store: HistoryStore | None = None, monotonic: Callable[[], float] = time.monotonic,
) -> MutationRunSummary:
    """Execute one time-boxed rotating mutation pass and optionally persist snapshots."""
    active_runner, active_clock = runner or CosmicRayMutationRunner(), clock or SystemClock()
    store = history_store or FileSystemHistoryStore(config.history_dir)
    start_t = monotonic()
    plan, targets, records, tool = _load_plan_inputs(
        config, runner=active_runner, now_utc=active_clock.now_utc(),
        git_history_reader=git_history_reader or SubprocessGitHistoryReader(), history_store=store,
    )
    git = (git_reader or SubprocessGitReader()).read_head(config.repo_dir)
    evaluated_now, budget_reached = _execute_budgeted_queue(
        config, plan, records, runner=active_runner, tool=tool, git_sha=git.sha,
        clock=active_clock, monotonic=monotonic, start_t=start_t,
    )
    elapsed = max(0.0, monotonic() - start_t)
    snap, point = build_mutation_snapshot(
        repository=config.repository, git=git, generated_at=active_clock.now_utc(), tool_info=tool,
        records=tuple(records.values()), eligible_module_count=len(targets),
        modules_evaluated_now=evaluated_now, modules_skipped_fresh=len(plan.skipped),
        elapsed_seconds=elapsed, time_budget_seconds=config.time_budget_seconds,
        time_budget_reached=budget_reached, history=store.load_history("mutation"),
    )
    if config.write_history:
        _persist_outputs(store, snap, point)
    return MutationRunSummary(snap, point, plan, evaluated_now, len(plan.skipped), elapsed, budget_reached)
