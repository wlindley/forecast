"""Shared subprocess boundary typing and error formatting helpers.

User docs:
    Type-annotate injectable `subprocess.run` boundaries with `RunCommand` and
    extract concise failure messages with `format_process_error(proc)`.

Maintainer docs:
    Mutually independent stdlib-only leaf module in `forecast_common`.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable

RunCommand = Callable[..., subprocess.CompletedProcess[str]]


def format_process_error(proc: subprocess.CompletedProcess[str]) -> str:
    """Return stripped stderr, falling back to stdout, then `exit <returncode>`."""
    stderr = (proc.stderr or "").strip()
    if stderr:
        return stderr
    stdout = (proc.stdout or "").strip()
    if stdout:
        return stdout
    return f"exit {proc.returncode}"
