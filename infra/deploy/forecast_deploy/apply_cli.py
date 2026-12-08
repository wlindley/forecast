"""Thin privileged CLI entrypoint for `/usr/local/libexec/forecast-deploy-apply`.

User docs:
    Invoked via narrow `sudoers` rules by `forecast-deploy`:
        sudo /usr/local/libexec/forecast-deploy-apply activate <release_id>
        sudo /usr/local/libexec/forecast-deploy-apply status

Maintainer docs:
    Security boundary: accepts ONLY `activate <release_id>` or `status` with
    zero CLI path overrides so `sudoers` wildcard `activate *` cannot redirect
    root writes to arbitrary directories. Exit codes: 0 ok, 1 runtime error,
    2 usage/validation error.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import TextIO

from forecast_deploy.apply_release import ReleaseActivator
from forecast_deploy.boundaries import SubprocessRunner
from forecast_deploy.models import DeployError, DeployPaths


def _default_activator() -> ReleaseActivator:
    return ReleaseActivator(DeployPaths(), SubprocessRunner())


def main(
    argv: Sequence[str] | None = None,
    *,
    activator: ReleaseActivator | None = None,
    stream: TextIO | None = None,
) -> int:
    """Parse strict positional-only args and delegate to `ReleaseActivator`."""
    args = list(sys.argv[1:] if argv is None else argv)
    out = stream or sys.stdout
    act = activator or _default_activator()
    # Why: reject any extra flags/tokens so `sudoers` `activate *` cannot inject overrides.
    if args == ["status"]:
        out.write(act.status() + "\n")
        return 0
    if len(args) == 2 and args[0] == "activate" and not args[1].startswith("-"):
        try:
            summary = act.activate(args[1])
        except ValueError as exc:
            out.write(f"Validation error: {exc}\n")
            return 2
        except DeployError as exc:
            out.write(f"Activation error: {exc}\n")
            return 1
        out.write(json.dumps(asdict(summary), indent=2) + "\n")
        return 0
    out.write("Usage: forecast-deploy-apply {activate <release_id> | status}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
