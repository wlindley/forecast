"""Thin unprivileged CLI entrypoint for `forecast-deploy` workflows and operators.

User docs:
    Deploy a checked-out commit:
        python3 -m forecast_deploy.cli deploy --source <dir> --sha <sha>
    Roll back to the previous (or named) release:
        python3 -m forecast_deploy.cli rollback [--to <release_id>]
    List retained releases newest-first:
        python3 -m forecast_deploy.cli list-releases

Maintainer docs:
    Depends on `deployer`, `boundaries`, and `models`. Prints structured JSON
    for `deploy`/`rollback` and newline-delimited IDs for `list-releases`.
    Exit codes: 0 success, 1 deploy/health failure, 2 argument/validation error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from forecast_deploy.boundaries import SubprocessRunner, SystemClock, UrllibHttpClient
from forecast_deploy.deployer import Deployer
from forecast_deploy.models import (
    DEFAULT_HEALTH_TIMEOUT_SECONDS,
    DEFAULT_HEALTH_URL,
    DeployError,
    DeployPaths,
    HealthConfig,
)

DeployerFactory = Callable[[DeployPaths, HealthConfig, int], Deployer]


def _default_factory(paths: DeployPaths, health_cfg: HealthConfig, keep_releases: int) -> Deployer:
    return Deployer(
        paths, SubprocessRunner(), UrllibHttpClient(), SystemClock(),
        health_cfg=health_cfg, keep_releases=keep_releases,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecast-deploy", description="Atomic forecast-data deployer.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dep = sub.add_parser("deploy", help="Stage, activate, health-check, and prune a release.")
    p_dep.add_argument("--source", required=True, type=Path, help="Repository checkout directory.")
    p_dep.add_argument("--sha", required=True, help="Full or >=12-char hex git SHA.")
    p_dep.add_argument("--root", type=Path, default=Path("/opt/forecast-data"))
    p_dep.add_argument("--keep", type=int, default=5)
    p_dep.add_argument("--health-url", default=DEFAULT_HEALTH_URL)
    p_dep.add_argument("--health-timeout", type=float, default=DEFAULT_HEALTH_TIMEOUT_SECONDS)

    p_rb = sub.add_parser("rollback", help="Activate previous or specified release.")
    p_rb.add_argument("--to", dest="target_id", default=None, help="Optional release ID to restore.")
    p_rb.add_argument("--root", type=Path, default=Path("/opt/forecast-data"))
    p_rb.add_argument("--health-url", default=DEFAULT_HEALTH_URL)
    p_rb.add_argument("--health-timeout", type=float, default=DEFAULT_HEALTH_TIMEOUT_SECONDS)

    p_ls = sub.add_parser("list-releases", help="List staged releases newest-first.")
    p_ls.add_argument("--root", type=Path, default=Path("/opt/forecast-data"))
    return parser


def _dispatch(args: argparse.Namespace, deployer_factory: DeployerFactory, out: TextIO) -> int:
    paths = DeployPaths(args.root)
    hcfg = HealthConfig(
        url=getattr(args, "health_url", DEFAULT_HEALTH_URL),
        timeout_seconds=getattr(args, "health_timeout", DEFAULT_HEALTH_TIMEOUT_SECONDS),
    )
    deployer = deployer_factory(paths, hcfg, getattr(args, "keep", 5))
    if args.command == "list-releases":
        for rid in deployer.list_releases():
            out.write(rid + "\n")
        return 0
    outcome = (
        deployer.deploy(args.source, args.sha)
        if args.command == "deploy"
        else deployer.rollback(args.target_id)
    )
    out.write(json.dumps(asdict(outcome), indent=2) + "\n")
    return 0 if outcome.ok else 1


def main(
    argv: Sequence[str] | None = None,
    *,
    deployer_factory: DeployerFactory = _default_factory,
    stream: TextIO | None = None,
) -> int:
    """Parse CLI args, run the requested deploy action, and return process exit code."""
    out = stream or sys.stdout
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        return _dispatch(args, deployer_factory, out)
    except ValueError as exc:
        out.write(f"Validation error: {exc}\n")
        return 2
    except DeployError as exc:
        out.write(f"Deploy error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
