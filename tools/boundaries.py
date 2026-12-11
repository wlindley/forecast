"""Subprocess execution boundary protocol for `tools/` test runners.

User docs:
    Subclass `SubprocessRunner` in `tools/tests/fakes.py` when writing
    deterministic fakes injected as `run_cmd` into `tools/run_tests.py`.

Maintainer docs:
    Stdlib-only leaf boundary module under `tools/` matching the callable
    `subprocess.run(..., cwd=..., text=True)` contract typed as
    `forecast_common.subprocess_util.RunCommand`.
"""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class SubprocessRunner(Protocol):
    """Callable subprocess boundary matching `run_cmd(cmd, *, cwd=..., ...)`."""

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]: ...
