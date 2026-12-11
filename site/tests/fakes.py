"""Hand-written boundary fakes for `site/tests`."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from boundaries import CommandEnvironment  # noqa: E402


class FakeEnv(CommandEnvironment):
    """Deterministic `CommandEnvironment` fake mapping binaries to `(rc, stdout)`."""

    def __init__(self, bins: dict[str, str], versions: dict[str, tuple[int, str]]) -> None:
        self._bins = bins
        self._versions = versions

    def which(self, name: str) -> str | None:
        return self._bins.get(name)

    def run_cmd(self, cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        rc, out = self._versions.get(cmd[0], (1, ""))
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")
