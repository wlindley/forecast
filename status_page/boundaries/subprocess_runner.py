"""Subprocess invocation boundary protocol for `status_page`.

User docs:
    Subclass or conform to `SubprocessRunner` when writing hand-written test
    fakes passed as `run_cmd` to `SubprocessGitReader`,
    `SubprocessGitHistoryReader`, or `SubprocessTestSuiteRunner`.

Maintainer docs:
    Stdlib-only leaf boundary module defining a minimal callable `Protocol`
    matching the `run_cmd(cmd, *, cwd=..., ...)` invocation contract shared by
    `status_page.boundaries` subprocess adapters.
"""
from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class SubprocessRunner(Protocol):
    """Callable subprocess boundary matching `subprocess.run(..., text=True)`."""

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]: ...
