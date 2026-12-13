from __future__ import annotations

import subprocess
from collections.abc import Callable

RunCommand = Callable[..., subprocess.CompletedProcess[str]]


def format_process_error(proc: subprocess.CompletedProcess[str]) -> str:
    stderr = (proc.stderr or "").strip()
    if stderr:
        return stderr
    stdout = (proc.stdout or "").strip()
    if stdout:
        return stdout
    return f"exit {proc.returncode}"
