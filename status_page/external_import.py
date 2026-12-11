"""Validated external `SectionSnapshot` importer for the `status-data` history store.

User docs:
    Call `import_external_snapshot(section_id=..., store=..., clock=..., url=...)`
    (or pass `file_path=...`) to validate an externally produced section snapshot,
    persist `latest.json` without duplicating history rows, append deduplicated
    `HistoryPoint` entries to `history.jsonl`, and update `meta.json`.

Maintainer docs:
    Depends on `forecast_common.clock`, `status_page.boundaries.{history,http}`,
    `status_page.codecs`, and `status_page.models`. Always validates loopback
    URLs before invoking `HttpFetcher` so even fake fetchers honor the boundary.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from forecast_common.clock import Clock
from status_page.boundaries.history import HistoryStore
from status_page.boundaries.http import HttpFetcher, UrllibHttpFetcher, validate_loopback_url
from status_page.codecs import validate_section_id
from status_page.models import SectionSnapshot, SectionStatus


class ExternalImportError(ValueError):
    """Raised when an imported external snapshot is malformed or mismatched."""


@dataclass(frozen=True)
class ExternalImportResult:
    """Summary returned after importing an external section snapshot."""

    section_id: str
    status: SectionStatus
    generated_at: datetime
    history_added: int
    history_skipped: int


def _load_snapshot_text(
    *,
    url: str | None,
    file_path: Path | None,
    fetcher: HttpFetcher | None,
    timeout_seconds: float,
) -> str:
    if (url is None) == (file_path is None):
        raise ValueError("Provide exactly one of url or file_path")
    if url is not None:
        safe_url = validate_loopback_url(url)
        active_fetcher = fetcher if fetcher is not None else UrllibHttpFetcher()
        return active_fetcher.fetch_text(safe_url, timeout_seconds=timeout_seconds)
    assert file_path is not None
    try:
        return Path(file_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ExternalImportError(f"Failed reading snapshot file {file_path}: {exc}") from exc


def _parse_external_snapshot(raw_text: str, expected_section_id: str) -> SectionSnapshot:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ExternalImportError(f"Invalid snapshot JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ExternalImportError("Snapshot JSON root must be an object")
    try:
        snapshot = SectionSnapshot.from_dict(parsed)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExternalImportError(f"Invalid SectionSnapshot schema: {exc}") from exc
    if snapshot.section_id != expected_section_id:
        raise ExternalImportError(
            f"Section ID mismatch: expected {expected_section_id!r}, got {snapshot.section_id!r}"
        )
    return snapshot


def import_external_snapshot(
    *,
    section_id: str,
    store: HistoryStore,
    clock: Clock,
    url: str | None = None,
    file_path: Path | None = None,
    fetcher: HttpFetcher | None = None,
    timeout_seconds: float = 10.0,
) -> ExternalImportResult:
    """Fetch/read, validate, and persist an external section snapshot into `store`."""
    safe_section_id = validate_section_id(section_id)
    raw_text = _load_snapshot_text(
        url=url, file_path=file_path, fetcher=fetcher, timeout_seconds=timeout_seconds
    )
    snapshot = _parse_external_snapshot(raw_text, safe_section_id)
    # Persist `latest.json` without embedded history so `history.jsonl` stays single-sourced.
    store.save_latest(replace(snapshot, history=()))
    added = 0
    skipped = 0
    for point in snapshot.history:
        if store.append_history(safe_section_id, point):
            added += 1
        else:
            skipped += 1
    store.write_meta(clock.now_utc())
    return ExternalImportResult(
        section_id=snapshot.section_id,
        status=snapshot.status,
        generated_at=snapshot.generated_at,
        history_added=added,
        history_skipped=skipped,
    )
