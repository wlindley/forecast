from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class SubprocessRunner(Protocol):

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]: ...
