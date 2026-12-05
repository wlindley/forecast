"""Object storage boundary protocol and `gcloud storage` CLI adapter.

User docs:
    Construct `GcsCliObjectStore()` and pass it to backup/restore services
    to sync directories (`sync_up`/`sync_down`), copy single files
    (`upload_file`/`download_file`), or list GCS prefixes (`list_objects`).
    All remote targets must be valid `gs://<bucket>/...` URIs.

Maintainer docs:
    Leaf module in `forecast_data.boundaries` (stdlib only). Uses the
    pre-installed `gcloud storage` CLI via an injectable `runner` callable so
    we avoid extra GCP Python client dependencies and can test exact command
    construction without invoking real subprocesses or mocks.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[[Sequence[str]], CommandResult]


class ObjectStoreError(RuntimeError):
    def __init__(self, command: Sequence[str], returncode: int, stderr: str) -> None:
        self.command = tuple(command)
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"Command failed ({returncode}): {' '.join(self.command)}: {stderr.strip()}")


@runtime_checkable
class ObjectStore(Protocol):
    def sync_up(self, local_dir: Path, remote_prefix: str, *, delete_unmatched: bool = False) -> None: ...
    def sync_down(self, remote_prefix: str, local_dir: Path, *, delete_unmatched: bool = False) -> None: ...
    def upload_file(self, local_path: Path, remote_uri: str) -> None: ...
    def download_file(self, remote_uri: str, local_path: Path) -> None: ...
    def list_objects(self, remote_prefix: str) -> tuple[str, ...]: ...


def _default_runner(args: Sequence[str]) -> CommandResult:
    proc = subprocess.run(list(args), capture_output=True, text=True, check=False)
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def _validate_gcs_uri(uri: str) -> str:
    if not isinstance(uri, str) or not uri.startswith("gs://") or any(ch.isspace() for ch in uri):
        raise ValueError(f"Expected gs://<bucket>/... URI without whitespace, got {uri!r}")
    bucket = uri.removeprefix("gs://").split("/", 1)[0]
    if not bucket:
        raise ValueError(f"GCS URI missing bucket name: {uri!r}")
    return uri


class GcsCliObjectStore:
    def __init__(self, *, gcloud_bin: str = "gcloud", runner: CommandRunner | None = None) -> None:
        self._gcloud = gcloud_bin
        self._runner = runner or _default_runner

    def _run(self, *subargs: str) -> CommandResult:
        cmd = (self._gcloud, "storage", *subargs)
        result = self._runner(cmd)
        if result.returncode != 0:
            raise ObjectStoreError(cmd, result.returncode, result.stderr)
        return result

    def _rsync(self, src: str, dst: str, delete_unmatched: bool) -> None:
        flags = ("--delete-unmatched-destination-objects",) if delete_unmatched else ()
        self._run("rsync", "--recursive", *flags, src, dst)

    def sync_up(self, local_dir: Path, remote_prefix: str, *, delete_unmatched: bool = False) -> None:
        self._rsync(str(local_dir), _validate_gcs_uri(remote_prefix), delete_unmatched)

    def sync_down(self, remote_prefix: str, local_dir: Path, *, delete_unmatched: bool = False) -> None:
        self._rsync(_validate_gcs_uri(remote_prefix), str(local_dir), delete_unmatched)

    def upload_file(self, local_path: Path, remote_uri: str) -> None:
        self._run("cp", str(local_path), _validate_gcs_uri(remote_uri))

    def download_file(self, remote_uri: str, local_path: Path) -> None:
        self._run("cp", _validate_gcs_uri(remote_uri), str(local_path))

    def list_objects(self, remote_prefix: str) -> tuple[str, ...]:
        uri = _validate_gcs_uri(remote_prefix)
        cmd = (self._gcloud, "storage", "ls", uri)
        result = self._runner(cmd)
        if result.returncode != 0:
            # `gcloud storage ls` exits 1 when a prefix is simply empty.
            if "matched no objects" in result.stderr.lower():
                return ()
            raise ObjectStoreError(cmd, result.returncode, result.stderr)
        return tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
