from __future__ import annotations

import subprocess
from collections.abc import Callable

RunCommand = Callable[..., subprocess.CompletedProcess[str]]


def _clean_output(raw: str | bytes | None) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()
    return (raw or "").strip()


def format_process_error(proc: subprocess.CompletedProcess[str]) -> str:
    stderr = _clean_output(proc.stderr)
    if stderr:
        return stderr
    stdout = _clean_output(proc.stdout)
    if stdout:
        return stdout
    return f"exit {proc.returncode}"


def format_cli_error(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        detail = _clean_output(exc.stderr) or _clean_output(exc.stdout)
        return f"{exc}: {detail}" if detail else str(exc)
    return str(exc)
