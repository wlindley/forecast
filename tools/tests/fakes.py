from __future__ import annotations

import subprocess
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

from boundaries import SubprocessRunner


class FakeRunner(SubprocessRunner):

    def __init__(self, responses: dict[str, tuple[int, str]]) -> None:
        self._responses = responses
        self._lock = threading.Lock()
        self.calls: list[tuple[tuple[str, ...], Path]] = []
        self.envs: list[dict[str, str] | None] = []

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str] | None = None,
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        with self._lock:
            self.calls.append((tuple(cmd), cwd))
            self.envs.append(None if env is None else dict(env))
        if "-s" in cmd:
            rc, output = self._responses[cmd[cmd.index("-s") + 1]]
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "mypy" in cmd:
            rc, output = self._responses.get("mypy", (0, "Success: no issues found\n"))
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "combine" in cmd:
            rc, output = self._responses.get("coverage:combine", (0, ""))
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "json" in cmd:
            rc, output = self._responses.get("coverage:json", (0, ""))
            if rc == 0 and "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_text('{"files": {}, "totals": {}}\n', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        if "unittest" in cmd:
            rc, output = self._responses.get("unittest:shard", (0, "Ran 1 test in 0.01s\nOK\n"))
            return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")
        raise KeyError(f"Unexpected command: {cmd!r}")
