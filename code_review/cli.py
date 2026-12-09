"""Thin CLI entrypoint for `python3 -m code_review`.

User docs:
    Run one nightly anchored qualitative review pass:
        python3 -m code_review run --repo-dir . --history-dir /tmp/status-data
    Inspect the pinned BARS rubric version, hash, and prompt hash:
        python3 -m code_review rubric-info

Maintainer docs:
    Depends strictly on the public `code_review`, `forecast_common`, and
    `status_page` facades so `thin_entrypoint` passes with zero allowlist entries.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from code_review import (
    DEFAULT_AUDIT_UNITS,
    DEFAULT_MAX_CLAUDE_QUOTA_PCT,
    DEFAULT_MAX_UNITS,
    DEFAULT_MIN_MODULE_SLOC,
    DEFAULT_MODEL_CHAIN,
    DEFAULT_MONTHLY_BUDGET_USD,
    JudgeRunner,
    QuotaReader,
    ReviewConfig,
    compute_prompt_hash,
    load_default_rubric,
    run_review_pipeline,
)
from forecast_common.clock import Clock
from status_page import GitHistoryReader, GitReader


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="code_review", description="Advisory anchored qualitative LLM code review.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Evaluate cache misses by hotspot priority and emit status-page snapshot.")
    run_p.add_argument("--repo-dir", type=Path, default=Path("."), help="Repository root directory.")
    run_p.add_argument("--history-dir", type=Path, required=True, help="Directory holding `status-data` snapshots & cache.")
    run_p.add_argument("--repository", default="wlindley/forecast", help="GitHub owner/repo for blob permalinks.")
    run_p.add_argument("--models", default=",".join(DEFAULT_MODEL_CHAIN), help="Comma-separated model fallback chain.")
    run_p.add_argument("--min-sloc", type=int, default=DEFAULT_MIN_MODULE_SLOC, help="Minimum production SLOC threshold.")
    run_p.add_argument("--max-units", type=int, default=DEFAULT_MAX_UNITS, help="Max cache-miss units to score per run.")
    run_p.add_argument("--audit-units", type=int, default=DEFAULT_AUDIT_UNITS, help="Random unchanged audit units per run.")
    run_p.add_argument("--max-claude-quota-pct", type=float, default=DEFAULT_MAX_CLAUDE_QUOTA_PCT, help="Stop LLM calls when Claude quota used >= this %%.")
    run_p.add_argument("--monthly-budget-usd", type=float, default=DEFAULT_MONTHLY_BUDGET_USD, help="Fallback monthly estimated USD cap (0 disables).")
    run_p.add_argument("--no-write-history", action="store_true", help="Run without writing cache.json or snapshots.")
    sub.add_parser("rubric-info", help="Print active pinned BARS rubric metadata as JSON.")
    return parser


def _cmd_rubric_info(out: TextIO) -> int:
    rubric = load_default_rubric()
    info = {
        "rubricVersion": rubric.version, "rubricSha256": rubric.sha256,
        "rubricHash": rubric.short_hash, "promptHash": compute_prompt_hash(rubric),
        "dimensions": [d.to_metadata_dict() for d in rubric.dimensions],
    }
    out.write(json.dumps(info, indent=2) + "\n")
    return 0


def _cmd_run(
    args: argparse.Namespace, out: TextIO, *, judge: JudgeRunner | None, quota_reader: QuotaReader | None,
    clock: Clock | None, git_reader: GitReader | None, git_history_reader: GitHistoryReader | None, rng: random.Random | None,
) -> int:
    chain = tuple(m.strip() for m in str(args.models).split(",") if m.strip())
    if not chain:
        raise ValueError("--models must contain at least one model slug")
    cfg = ReviewConfig(
        repo_dir=args.repo_dir, history_dir=args.history_dir, repository=args.repository, model_chain=chain,
        min_sloc=args.min_sloc, max_units=args.max_units, audit_units=args.audit_units,
        max_claude_quota_pct=args.max_claude_quota_pct, monthly_budget_usd=args.monthly_budget_usd,
        write_history=not args.no_write_history,
    )
    summary = run_review_pipeline(
        cfg, judge=judge, quota_reader=quota_reader, clock=clock,
        git_reader=git_reader, git_history_reader=git_history_reader, rng=rng,
    )
    out.write(json.dumps({
        "summary": summary.snapshot.summary, "evaluatedNow": summary.evaluated_now, "auditedNow": summary.audited_now,
        "cacheHits": summary.cache_hits, "cacheMisses": summary.cache_misses,
        "quotaCapped": summary.quota_capped, "budgetCapped": summary.budget_capped,
    }, indent=2) + "\n")
    return 0


def main(
    argv: Sequence[str] | None = None, *, stream: TextIO | None = None,
    judge: JudgeRunner | None = None, quota_reader: QuotaReader | None = None,
    clock: Clock | None = None, git_reader: GitReader | None = None,
    git_history_reader: GitHistoryReader | None = None, rng: random.Random | None = None,
) -> int:
    """Parse CLI arguments and dispatch `code_review` subcommands."""
    out = stream or sys.stdout
    args = _build_parser().parse_args(argv)
    if args.command == "rubric-info":
        return _cmd_rubric_info(out)
    return _cmd_run(
        args, out, judge=judge, quota_reader=quota_reader, clock=clock,
        git_reader=git_reader, git_history_reader=git_history_reader, rng=rng,
    )


if __name__ == "__main__":
    raise SystemExit(main())
