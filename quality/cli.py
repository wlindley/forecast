"""Thin CLI entrypoint for running conformance checks and emitting JSON reports.

User docs:
    Verify ratchet gates (exit 0 on pass, 1 on violations/stale allowlist, 2 on error):
        python3 -m quality check [--repo-root .]
    Emit the full JSON or text quality report:
        python3 -m quality report [--json] [--repo-root .]

Maintainer docs:
    Top-level CLI entrypoint of the `quality` DAG. Imports only from the public
    `quality` package facade and stdlib (`argparse`, `json`, `sys`).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from quality import QualityReport, run_quality_analysis


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m quality", description="Run deterministic code-quality analyzers.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("check", "Run all analyzers and exit non-zero on new violations or stale allowlist entries."),
        ("report", "Print the deterministic quality report as human text or --json."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory.")
        p.add_argument("--layers", type=Path, default=None, help="Override layers.json path.")
        p.add_argument("--allowlist", type=Path, default=None, help="Override allowlist.json path.")
        if name == "report":
            p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    return parser


def _format_text(report: QualityReport) -> str:
    m = report.summary_metrics()
    lines = [
        f"Quality conformance: {'PASS' if report.passed else 'FAIL'}",
        f"  DAG: cycles={m['cycleCount']} layers={m['layerViolationCount']} deep={m['deepImportCount']} entrypoints={m['thinEntrypointCount']}",
        f"  Functions: >{report.fn_depth.max_sloc_limit}SLOC={m['overLimitFunctionCount']} pass_throughs={m['passThroughCount']} median_depth={m['medianDepthRatio']}",
        f"  Tests: mocks={m['mockUsageCount']} stray_fakes={m['strayFakeCount']} unbounded_fakes={m['fakeMissingBoundaryCount']} zero_assert={m['zeroAssertionTestCount']} priv_access={m['privateAttrAccessCount']}",
        f"  Docs: {m['documentedModuleCount']}/{m['totalModuleCount']} documented",
        f"  Ratchet: new={m['newViolationCount']} allowlisted={m['allowlistedViolationCount']} stale={m['staleAllowlistCount']}",
    ]
    for v in report.ratchet.new_violations:
        lines.append(f"  NEW [{v.kind.value}] {v.path}:{v.line} ({v.symbol}): {v.detail}")
    for key in report.ratchet.stale_allowlist_entries:
        lines.append(f"  STALE allowlist entry (remove it): {key}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None, *, stream: TextIO | None = None, err_stream: TextIO | None = None) -> int:
    """Execute the `quality` CLI and return a POSIX exit code (0 pass, 1 gate fail, 2 error)."""
    args = _build_parser().parse_args(argv)
    out = stream or sys.stdout
    err = err_stream or sys.stderr
    try:
        report = run_quality_analysis(args.repo_root, layers_path=args.layers, allowlist_path=args.allowlist)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        err.write(f"Error: {exc}\n")
        return 2
    if args.command == "report" and args.as_json:
        out.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        out.write(_format_text(report))
    return 0 if (args.command == "report" or report.passed) else 1
