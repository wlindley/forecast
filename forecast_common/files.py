"""Atomic text/directory write and streaming file hashing helpers.

User docs:
    Use `atomic_write_text` for crash-safe file updates, `swap_directory_atomic`
    for replacing staged directories with rollback on rename failure, and
    `sha256_file` for streaming SHA-256 digests over large files.

Maintainer docs:
    Mutually independent stdlib-only leaf module in `forecast_common`. Temp
    files and backup directories are always created in the target's parent
    directory so `os.replace`/`os.rename` stays on one filesystem.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def atomic_write_text(
    path: Path | str,
    content: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = False,
) -> Path:
    """Atomically write text via a same-directory temp file and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def swap_directory_atomic(
    staging_dir: Path | str,
    live_dir: Path | str,
    *,
    backup_prefix: str = ".swap-backup-",
) -> None:
    """Move `staging_dir` into `live_dir`, rolling back an existing dir on failure."""
    staging = Path(staging_dir)
    live = Path(live_dir)
    if not live.exists():
        os.rename(staging, live)
        return
    # Reserve a collision-free sibling path in `live.parent`, then free it for rename.
    backup = Path(tempfile.mkdtemp(prefix=backup_prefix, dir=live.parent))
    backup.rmdir()
    os.rename(live, backup)
    try:
        os.rename(staging, live)
    except BaseException:
        os.rename(backup, live)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def sha256_file(path: Path | str, *, chunk_size: int = 65536) -> str:
    """Compute a streaming lowercase SHA-256 hex digest of `path`."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
