"""External process-lookup and command-execution boundary protocol for `site/scripts`.

User docs:
    Implement `CommandEnvironment` (`which`, `run_cmd`) when writing
    deterministic offline fakes for `node_toolchain.detect_system_node` and
    `node_toolchain.ensure_node_toolchain`.

Maintainer docs:
    Stdlib-only leaf boundary module under `site/scripts/` keeping `site`
    free of cross-package dependencies per `quality/contract/layers.json`.
"""
from __future__ import annotations

import subprocess
from typing import Protocol


class CommandEnvironment(Protocol):
    """Host command-lookup (`which`) and subprocess-execution (`run_cmd`) boundary."""

    def which(self, name: str) -> str | None: ...

    def run_cmd(self, cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]: ...
