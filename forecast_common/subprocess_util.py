from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable, Mapping, Sequence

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


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        proc.kill()
    try:
        proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_in_process_group(
    argv: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    if not text:
        raise ValueError("run_in_process_group requires text=True")
    pipe = subprocess.PIPE if capture_output else None
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(env) if env is not None else None,
        stdout=pipe,
        stderr=pipe,
        text=True,
        start_new_session=hasattr(os, "killpg"),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        raise
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, argv, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
