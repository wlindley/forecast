from __future__ import annotations

import subprocess
from typing import Protocol


class CommandEnvironment(Protocol):

    def which(self, name: str) -> str | None: ...

    def run_cmd(self, cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]: ...
