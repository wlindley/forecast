"""Hand-written boundary fakes for `tools/tests`."""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from boundaries import SubprocessRunner


class FakeRunner(SubprocessRunner):
    """Minimal fake subprocess.run boundary returning scripted CompletedProcess values."""

    def __init__(self, responses: dict[str, tuple[int, str]]) -> None:
        self._responses = responses
        self.calls: list[tuple[tuple[str, ...], Path]] = []

    def __call__(self, cmd: Sequence[str], *, cwd: Path, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((tuple(cmd), cwd))
        if "-s" in cmd:
            rc, output = self._responses[cmd[cmd.index("-s") + 1]]
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "combine" in cmd:
            rc, output = self._responses.get("coverage:combine", (0, ""))
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "json" in cmd:
            rc, output = self._responses.get("coverage:json", (0, ""))
            if rc == 0 and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text('{"files": {}, "totals": {}}\n', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        raise KeyError(f"Unexpected command: {cmd!r}")
