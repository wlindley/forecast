"""External I/O boundaries and atomic filesystem primitives for `forecast_deploy`.

User docs:
    Use `SubprocessRunner`, `UrllibHttpClient`, and `SystemClock` in production
    entrypoints, or inject hand-written fakes implementing `CommandRunner`,
    `HttpClient`, and `Clock` in unit tests.

Maintainer docs:
    Depends only on `forecast_deploy.models` and Python 3.12 stdlib. Isolates
    subprocess, HTTP, wall/monotonic clock, `fcntl.flock`, and atomic symlink/file
    replacement so core orchestration modules stay deterministic and testable.
"""

from __future__ import annotations

import fcntl
import os
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from forecast_deploy.models import DeployError, ReleaseId


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: str


class CommandRunner(Protocol):
    def run(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult: ...


class HttpClient(Protocol):
    def get(self, url: str, *, timeout: float) -> HttpResponse: ...


class Clock(Protocol):
    def now_utc(self) -> datetime: ...
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SubprocessRunner:
    """Stdlib `subprocess.run` adapter for `CommandRunner`."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        proc = subprocess.run(
            list(cmd),
            env=dict(env) if env is not None else None,
            cwd=cwd,
            timeout=timeout,
            capture_output=True,
            text=True,
            check=False,
        )
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")


class UrllibHttpClient:
    """Stdlib `urllib.request` adapter for `HttpClient`."""

    def get(self, url: str, *, timeout: float) -> HttpResponse:
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return HttpResponse(resp.status, resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            return HttpResponse(exc.code, body)


class SystemClock:
    """Stdlib UTC/monotonic/sleep adapter for `Clock`."""

    def now_utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def atomic_symlink_swap(target: str, link: Path) -> None:
    """Atomically create or replace symlink `link -> target` via `os.replace`."""
    tmp = link.parent / f".{link.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        os.symlink(target, tmp)
        os.replace(tmp, link)
    except Exception:
        if tmp.is_symlink():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(
    path: Path, text: str, mode: int = 0o644, *, preserve_owner: bool = False,
) -> None:
    """Write UTF-8 `text` to a sibling temp file, fsync, chmod, and `os.replace`."""
    stat_info = path.stat() if (preserve_owner and path.exists()) else None
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        if stat_info is not None and os.geteuid() == 0:
            # Why: preserve root:forecast-data ownership on /etc/forecast-data/config.env.
            os.chown(tmp, stat_info.st_uid, stat_info.st_gid)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def read_current_release_id(current_link: Path) -> str | None:
    """Read and validate the active `ReleaseId` pointed to by `current_link`."""
    if not current_link.is_symlink():
        return None
    name = Path(os.readlink(current_link)).name
    try:
        return ReleaseId(name).value
    except ValueError:
        return None


@contextmanager
def acquire_deploy_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking `fcntl.flock` preventing concurrent deploys."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DeployError(f"Another deployment holds lock {lock_path}") from exc
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
