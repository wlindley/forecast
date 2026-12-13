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
    args = list(sys.argv[1:] if argv is None else argv)
    out = stream or sys.stdout
    act = activator or _default_activator()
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
