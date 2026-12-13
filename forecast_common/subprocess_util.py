"""Shared subprocess boundary typing and error formatting helpers.

User docs:
    Type-annotate injectable `subprocess.run` boundaries with `RunCommand`,
    extract concise failure messages with `format_process_error(proc)`, and
    format CLI exceptions (surfacing captured stderr/stdout on
    `subprocess.CalledProcessError`) with `format_cli_error(exc)`.

Maintainer docs:
    Mutually independent stdlib-only leaf module in `forecast_common`.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable

RunCommand = Callable[..., subprocess.CompletedProcess[str]]


def _clean_output(raw: str | bytes | None) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace").strip()
    return (raw or "").strip()


def format_process_error(proc: subprocess.CompletedProcess[str]) -> str:
    """Return stripped stderr, falling back to stdout, then `exit <returncode>`."""
    stderr = _clean_output(proc.stderr)
    if stderr:
        return stderr
    stdout = _clean_output(proc.stdout)
    if stdout:
        return stdout
    return f"exit {proc.returncode}"


def format_cli_error(exc: BaseException) -> str:
    """Format CLI exceptions, surfacing captured stderr/stdout for `CalledProcessError`."""
    if isinstance(exc, subprocess.CalledProcessError):
        # Why: subprocess calls use capture_output=True, so str(exc) omits stderr/stdout.
        detail = _clean_output(exc.stderr) or _clean_output(exc.stdout)
        return f"{exc}: {detail}" if detail else str(exc)
    return str(exc)
