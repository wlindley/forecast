from __future__ import annotations

import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from forecast_common.subprocess_util import RunCommand

_SNAP_GCLOUD_WRAPPER = "/snap/bin/gcloud"
_CLASSIC_SNAP_GCLOUD_BINS: tuple[str, ...] = (
    "/snap/google-cloud-cli/current/bin/gcloud",
    "/snap/google-cloud-sdk/current/bin/gcloud",
)


def _is_executable(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def resolve_gcloud_bin(
    gcloud_bin: str = "gcloud",
    *,
    which: Callable[[str], str | None] = shutil.which,
    is_executable: Callable[[str], bool] = _is_executable,
) -> str:
    if gcloud_bin != "gcloud":
        return gcloud_bin
    located = which("gcloud")
    if located is not None and os.path.normpath(located) != _SNAP_GCLOUD_WRAPPER:
        return gcloud_bin
    for candidate in _CLASSIC_SNAP_GCLOUD_BINS:
        if is_executable(candidate):
            return candidate
    return gcloud_bin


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
        which: Callable[[str], str | None] = shutil.which,
        is_executable: Callable[[str], bool] = _is_executable,
    ) -> None:
        self._gcloud = resolve_gcloud_bin(gcloud_bin, which=which, is_executable=is_executable)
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
