from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from forecast_common import validate_trace_filename
from forecast_common.clock import format_iso_utc, parse_iso_utc
from forecast_common.files import atomic_write_text
from status_page.boundaries.history import HistoryStore, HistoryStoreError
from status_page.codecs import canonical_json, read_json_object, validate_section_id
from status_page.models import SCHEMA_VERSION, HistoryPoint, SectionSnapshot


class FileSystemHistoryStore(HistoryStore):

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
            raw = read_json_object(path, "latest snapshot")
            snapshot = SectionSnapshot.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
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
        existing = self.load_history(section_id)
        if any(item.point_id == point.point_id for item in existing):
            return False
        ordered = merge_history_points(existing, (point,))
        _write_jsonl_points(path, ordered)
        return True

    def write_meta(self, updated_at: datetime) -> None:
        payload = {"schemaVersion": SCHEMA_VERSION, "updatedAt": format_iso_utc(updated_at)}
        atomic_write_text(self._root / "meta.json", canonical_json(payload) + "\n")

    def load_trace_raw(self, filename: str) -> str | None:
        path = self._root / "traces" / validate_trace_filename(filename)
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise HistoryStoreError(f"Failed reading trace shard at {path}: {exc}") from exc

    def save_trace_raw(self, filename: str, raw_json: str) -> None:
        path = self._root / "traces" / validate_trace_filename(filename)
        body = raw_json if raw_json.endswith("\n") else raw_json + "\n"
        atomic_write_text(path, body)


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


def _write_jsonl_points(path: Path, points: Iterable[HistoryPoint]) -> None:
    body = "".join(canonical_json(item.to_dict()) + "\n" for item in points)
    atomic_write_text(path, body)


def merge_history_points(
    existing: Iterable[HistoryPoint],
    incoming: Iterable[HistoryPoint],
    *,
    prefer_incoming: bool = False,
) -> tuple[HistoryPoint, ...]:
    merged: dict[str, HistoryPoint] = {pt.point_id: pt for pt in existing}
    for pt in incoming:
        if prefer_incoming or pt.point_id not in merged:
            merged[pt.point_id] = pt
    return tuple(sorted(merged.values(), key=lambda pt: (pt.timestamp, pt.point_id)))


_MONOTONIC_TIMESTAMP_FIELDS: dict[str, str] = {
    "latest.json": "generatedAt",
    "meta.json": "updatedAt",
}


def _read_json_timestamp(path: Path, field: str) -> datetime | None:
    try:
        raw = read_json_object(path, field)
        value = raw.get(field)
        if not isinstance(value, str):
            return None
        return parse_iso_utc(value, field)
    except ValueError:
        return None


def _is_older_than_existing(src: Path, dst: Path) -> bool:
    field = _MONOTONIC_TIMESTAMP_FIELDS.get(src.name)
    if field is None or not dst.is_file():
        return False
    src_ts = _read_json_timestamp(src, field)
    dst_ts = _read_json_timestamp(dst, field)
    return src_ts is not None and dst_ts is not None and dst_ts > src_ts


def sync_history_dir(src_dir: Path, dst_dir: Path, *, history_only: bool = False) -> int:
    src_root = Path(src_dir).resolve()
    dst_root = Path(dst_dir).resolve()
    if not src_root.is_dir():
        raise HistoryStoreError(f"Source history directory does not exist: {src_root}")
    synced = 0
    for src in sorted(p for p in src_root.rglob("*") if p.is_file()):
        rel = src.relative_to(src_root)
        if ".git" in rel.parts or (history_only and src.name != "history.jsonl"):
            continue
        dst = dst_root / rel
        if src.name == "history.jsonl":
            dst_points = _read_jsonl_points(dst) if dst.is_file() else []
            merged = merge_history_points(dst_points, _read_jsonl_points(src), prefer_incoming=True)
            _write_jsonl_points(dst, merged)
            synced += 1
        elif not _is_older_than_existing(src, dst):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            synced += 1
    return synced
