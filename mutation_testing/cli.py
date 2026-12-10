"""Thin CLI entrypoint for `python3 -m mutation_testing`.

User docs:
    Run one nightly time-boxed rotating mutation testing pass:
        python3 -m mutation_testing run --repo-dir . --history-dir /tmp/status-data
    Preview the prioritized rotation queue without running mutants:
        python3 -m mutation_testing plan --repo-dir . --history-dir /tmp/status-data --json

Maintainer docs:
    Depends strictly on the public `mutation_testing`, `forecast_common`, and
    `status_page` facades so `thin_entrypoint` passes with zero allowlist entries.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from forecast_common.clock import Clock
from status_page import GitHistoryReader, GitReader, HistoryStore

from mutation_testing import (
    DEFAULT_PER_MUTANT_TIMEOUT_SECONDS,
    DEFAULT_STALE_DAYS,
    DEFAULT_TIME_BUDGET_MINUTES,
    MutationConfig,
    MutationRunner,
    compute_rotation_plan,
    run_mutation_pipeline,
)


def _add_common_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--repo-dir", type=Path, default=Path("."), help="Repository root directory.")
    subparser.add_argument("--history-dir", type=Path, required=True, help="Directory holding `status-data` snapshots.")
    subparser.add_argument("--repository", default="wlindley/forecast", help="GitHub owner/repo for links.")
    subparser.add_argument("--stale-days", type=int, default=DEFAULT_STALE_DAYS, help="Re-test unchanged modules after N days.")
    subparser.add_argument("--force", action="store_true", help="Ignore fresh content-hash cache and queue all modules.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mutation_testing", description="Advisory nightly rotating mutation testing.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run mutation tests within time budget and emit status-data snapshot.")
    _add_common_args(run_p)
    run_p.add_argument("--time-budget-minutes", type=int, default=DEFAULT_TIME_BUDGET_MINUTES, help="Wall-clock budget in minutes.")
    run_p.add_argument("--max-modules", type=int, default=0, help="Optional max modules to evaluate (0 = unlimited within budget).")
    run_p.add_argument("--per-mutant-timeout", type=float, default=DEFAULT_PER_MUTANT_TIMEOUT_SECONDS, help="Per-mutant timeout in seconds.")
    run_p.add_argument("--no-write-history", action="store_true", help="Run without writing snapshots/mutation/*.")

    plan_p = sub.add_parser("plan", help="Print the prioritized rotation queue without running mutants.")
    _add_common_args(plan_p)
    plan_p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON plan.")
    return parser


def _cmd_plan(
    args: argparse.Namespace, out: TextIO, *, runner: MutationRunner | None, clock: Clock | None,
    git_history_reader: GitHistoryReader | None, history_store: HistoryStore | None,
) -> int:
    cfg = MutationConfig(
        repo_dir=args.repo_dir, history_dir=args.history_dir, repository=args.repository,
        stale_days=args.stale_days, force=args.force, write_history=False,
    )
    plan = compute_rotation_plan(
        cfg, runner=runner, clock=clock, git_history_reader=git_history_reader, history_store=history_store,
    )
    if args.as_json:
        out.write(json.dumps(plan.to_dict(), indent=2) + "\n")
    else:
        out.write(f"Due: {len(plan.due)} | Skipped fresh: {len(plan.skipped)}\n")
        for item in plan.due:
            out.write(f"  [T{item.tier}:{item.reason}] {item.target.path} (rank={item.hotspot_rank:.2f}, score={item.priority_score:.2f})\n")
    return 0


def _cmd_run(
    args: argparse.Namespace, out: TextIO, *, runner: MutationRunner | None, clock: Clock | None,
    git_reader: GitReader | None, git_history_reader: GitHistoryReader | None,
    history_store: HistoryStore | None, monotonic: Callable[[], float],
) -> int:
    cfg = MutationConfig(
        repo_dir=args.repo_dir, history_dir=args.history_dir, repository=args.repository,
        time_budget_minutes=args.time_budget_minutes, max_modules=args.max_modules,
        stale_days=args.stale_days, per_mutant_timeout_seconds=args.per_mutant_timeout,
        force=args.force, write_history=not args.no_write_history,
    )
    res = run_mutation_pipeline(
        cfg, runner=runner, clock=clock, git_reader=git_reader,
        git_history_reader=git_history_reader, history_store=history_store, monotonic=monotonic,
    )
    out.write(json.dumps({
        "summary": res.snapshot.summary, "modulesEvaluatedNow": res.modules_evaluated_now,
        "modulesSkippedFresh": res.modules_skipped_fresh, "elapsedSeconds": round(res.elapsed_seconds, 2),
        "timeBudgetReached": res.time_budget_reached,
    }, indent=2) + "\n")
    return 0


def main(
    argv: Sequence[str] | None = None, *, stream: TextIO | None = None,
    runner: MutationRunner | None = None, clock: Clock | None = None,
    git_reader: GitReader | None = None, git_history_reader: GitHistoryReader | None = None,
    history_store: HistoryStore | None = None, monotonic: Callable[[], float] = time.monotonic,
) -> int:
    """Parse CLI arguments and dispatch `mutation_testing` subcommands."""
    out = stream or sys.stdout
    args = _build_parser().parse_args(argv)
    if args.command == "plan":
        return _cmd_plan(
            args, out, runner=runner, clock=clock,
            git_history_reader=git_history_reader, history_store=history_store,
        )
    return _cmd_run(
        args, out, runner=runner, clock=clock, git_reader=git_reader,
        git_history_reader=git_history_reader, history_store=history_store, monotonic=monotonic,
    )


if __name__ == "__main__":
    raise SystemExit(main())
