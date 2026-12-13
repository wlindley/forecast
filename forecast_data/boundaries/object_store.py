from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

from forecast_common.subprocess_util import RunCommand


class ObjectStore(ABC):
    @abstractmethod
    def rsync(self, src: str | Path, dst: str | Path, *, delete_unmatched: bool = False) -> None: ...

    @abstractmethod
    def cp(self, src: str | Path, dst: str | Path) -> None: ...

    @abstractmethod
    def ls(self, remote_prefix: str) -> tuple[str, ...]: ...


class GcsCliObjectStore(ObjectStore):

    def __init__(
        self,
        *,
        gcloud_bin: str = "gcloud",
        run: RunCommand = subprocess.run,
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
            if "matched no objects" in (exc.stderr or "").lower():
                return ()
            raise
        return tuple(line.strip() for line in proc.stdout.splitlines() if line.strip())
