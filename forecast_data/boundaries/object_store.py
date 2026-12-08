"""Object storage boundary ABC and thin `gcloud storage` CLI adapter.

User docs:
    Construct `GcsCliObjectStore()` to run `gcloud storage` `rsync`, `cp`,
    and `ls` operations. Subprocess failures propagate as standard
    `subprocess.CalledProcessError`.

Maintainer docs:
    Leaf module in `forecast_data.boundaries` (stdlib only). Mirrors the three
    `gcloud storage` primitives (`rsync`, `cp`, `ls`) so test fakes stay
    minimal and the production adapter is a thin wrapper around `subprocess.run`.
"""
from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable


class ObjectStore(ABC):
    @abstractmethod
    def rsync(self, src: str | Path, dst: str | Path, *, delete_unmatched: bool = False) -> None: ...

    @abstractmethod
    def cp(self, src: str | Path, dst: str | Path) -> None: ...

    @abstractmethod
    def ls(self, remote_prefix: str) -> tuple[str, ...]: ...


class GcsCliObjectStore(ObjectStore):
    """Thin `gcloud storage` CLI wrapper implementing `ObjectStore`."""

    def __init__(
        self,
        *,
        gcloud_bin: str = "gcloud",
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self._gcloud = gcloud_bin
        self._run_cmd = run

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return self._run_cmd(
            [self._gcloud, "storage", *args],
            capture_output=True,
            text=True,
            check=True,
        )

    def rsync(self, src: str | Path, dst: str | Path, *, delete_unmatched: bool = False) -> None:
        flags = ("--delete-unmatched-destination-objects",) if delete_unmatched else ()
        self._run("rsync", "--recursive", *flags, str(src), str(dst))

    def cp(self, src: str | Path, dst: str | Path) -> None:
        self._run("cp", str(src), str(dst))

    def ls(self, remote_prefix: str) -> tuple[str, ...]:
        try:
            proc = self._run("ls", remote_prefix)
        except subprocess.CalledProcessError as exc:
            # `gcloud storage ls` exits 1 when a prefix is simply empty.
            if "matched no objects" in (exc.stderr or "").lower():
                return ()
            raise
        return tuple(line.strip() for line in proc.stdout.splitlines() if line.strip())
