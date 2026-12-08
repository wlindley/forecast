"""Append-only historical snapshot store ABC and filesystem implementation.

User docs:
    Point `FileSystemHistoryStore(history_dir)` at a local checkout of the
    `status-data` orphan branch (or any temporary directory in tests) to load
    and append section snapshots and time-series history points.

Maintainer docs:
    Depends only on `status_page.models` and `status_page.codecs`. Writes use
    same-directory temporary files followed by `os.replace` so partial writes
    never leave corrupted JSON/JSONL files. Keeping storage behind the
    `HistoryStore` ABC lets callers swap git for object storage without
    changing collectors or the site builder.
"""
from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from status_page.codecs import canonical_json, format_iso_utc, validate_section_id
from status_page.models import SCHEMA_VERSION, HistoryPoint, SectionSnapshot


class HistoryStoreError(RuntimeError):
    """Raised when stored history files are corrupted or violate schema."""


class HistoryStore(ABC):
    """Abstract persistence boundary for latest section snapshots and history."""

    @abstractmethod
    def load_latest(self, section_id: str) -> SectionSnapshot | None: ...

    @abstractmethod
    def save_latest(self, snapshot: SectionSnapshot) -> None: ...

    @abstractmethod
    def load_history(self, section_id: str) -> tuple[HistoryPoint, ...]: ...

    @abstractmethod
    def append_history(self, section_id: str, point: HistoryPoint) -> bool: ...

    @abstractmethod
    def write_meta(self, updated_at: datetime) -> None: ...


class FileSystemHistoryStore(HistoryStore):
    """Atomic JSON/JSONL `HistoryStore` rooted at a local directory."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def _section_dir(self, section_id: str) -> Path:
        safe_id = validate_section_id(section_id)
        return self._root / "snapshots" / safe_id

    def load_latest(self, section_id: str) -> SectionSnapshot | None:
        path = self._section_dir(section_id) / "latest.json"
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise HistoryStoreError(f"{path} must contain a JSON object")
            snapshot = SectionSnapshot.from_dict(raw)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise HistoryStoreError(f"Corrupted latest snapshot at {path}: {exc}") from exc
        if snapshot.section_id != section_id:
            raise HistoryStoreError(
                f"Section ID mismatch in {path}: expected {section_id!r}, got {snapshot.section_id!r}"
            )
        return snapshot

    def save_latest(self, snapshot: SectionSnapshot) -> None:
        path = self._section_dir(snapshot.section_id) / "latest.json"
        atomic_write_text(path, canonical_json(snapshot.to_dict()) + "\n")

    def load_history(self, section_id: str) -> tuple[HistoryPoint, ...]:
        path = self._section_dir(section_id) / "history.jsonl"
        if not path.exists():
            return ()
        points = _read_jsonl_points(path)
        return tuple(sorted(points, key=lambda pt: (pt.timestamp, pt.point_id)))

    def append_history(self, section_id: str, point: HistoryPoint) -> bool:
        path = self._section_dir(section_id) / "history.jsonl"
        existing = list(self.load_history(section_id))
        if any(item.point_id == point.point_id for item in existing):
            return False
        existing.append(point)
        ordered = sorted(existing, key=lambda pt: (pt.timestamp, pt.point_id))
        body = "".join(canonical_json(item.to_dict()) + "\n" for item in ordered)
        atomic_write_text(path, body)
        return True

    def write_meta(self, updated_at: datetime) -> None:
        payload = {"schemaVersion": SCHEMA_VERSION, "updatedAt": format_iso_utc(updated_at)}
        atomic_write_text(self._root / "meta.json", canonical_json(payload) + "\n")


def _read_jsonl_points(path: Path) -> list[HistoryPoint]:
    points: list[HistoryPoint] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise HistoryStoreError(f"Failed reading history at {path}: {exc}") from exc
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError("line must be a JSON object")
            points.append(HistoryPoint.from_dict(raw))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise HistoryStoreError(f"Corrupted JSONL at {path}:{line_no}: {exc}") from exc
    return points


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a same-directory temp file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
