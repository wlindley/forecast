from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from forecast_common import extract_trace_paths, trace_filename_from_path
from forecast_common.clock import Clock
from forecast_common.validation import require_pos_int
from status_page.boundaries.history import HistoryStore
from status_page.boundaries.http import HttpFetcher, UrllibHttpFetcher, validate_loopback_url
from status_page.codecs import validate_section_id
from status_page.models import SectionSnapshot, SectionStatus


class ExternalImportError(ValueError):
    pass


@dataclass(frozen=True)
class ExternalImportResult:

    section_id: str
    status: SectionStatus
    generated_at: datetime
    history_added: int
    history_skipped: int


def _resolve_fetcher(fetcher: HttpFetcher | None, max_bytes: int | None) -> HttpFetcher:
    if fetcher is not None:
        return fetcher
    return UrllibHttpFetcher(max_bytes=max_bytes) if max_bytes is not None else UrllibHttpFetcher()


def _load_snapshot_text(
    *,
    url: str | None,
    file_path: Path | None,
    fetcher: HttpFetcher | None,
    timeout_seconds: float,
    max_bytes: int | None = None,
) -> str:
    if (url is None) == (file_path is None):
        raise ValueError("Provide exactly one of url or file_path")
    if url is not None:
        return _resolve_fetcher(fetcher, max_bytes).fetch_text(validate_loopback_url(url), timeout_seconds=timeout_seconds)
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


def _reject_non_finite_constant(token: str) -> None:
    raise ExternalImportError(f"Non-finite JSON constant in trace shard: {token!r}")


def _validate_trace_shard_json(raw_text: str, label: str) -> str:
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    except json.JSONDecodeError as exc:
        raise ExternalImportError(f"Invalid trace shard JSON for {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ExternalImportError(f"Trace shard {label} must be a JSON object")
    return raw_text


def _import_referenced_traces(
    snapshot: SectionSnapshot, store: HistoryStore, *, url: str | None,
    file_path: Path | None, traces_dir: Path | None,
    fetcher: HttpFetcher | None, timeout_seconds: float, max_bytes: int | None,
) -> None:
    try:
        trace_paths = extract_trace_paths(snapshot.payload)
    except ValueError as exc:
        raise ExternalImportError(str(exc)) from exc
    if not trace_paths:
        return
    if url is not None:
        parsed_url = urlparse(validate_loopback_url(url))
        active_fetcher = _resolve_fetcher(fetcher, max_bytes)
        for tp in trace_paths:
            fname = trace_filename_from_path(tp)
            shard_url = validate_loopback_url(f"{parsed_url.scheme}://{parsed_url.netloc}/api/snapshots/traces/{fname}")
            raw = active_fetcher.fetch_text(shard_url, timeout_seconds=timeout_seconds)
            store.save_trace_raw(fname, _validate_trace_shard_json(raw, fname))
        return
    assert file_path is not None
    src_dir = Path(traces_dir) if traces_dir is not None else Path(file_path).parent / "traces"
    for tp in trace_paths:
        fname = trace_filename_from_path(tp)
        shard_path = src_dir / fname
        if not shard_path.is_file():
            continue
        raw = shard_path.read_text(encoding="utf-8")
        store.save_trace_raw(fname, _validate_trace_shard_json(raw, fname))


def _enforce_max_age(snapshot: SectionSnapshot, now_utc: datetime, max_age_seconds: int | None) -> None:
    if max_age_seconds is None:
        return
    limit = require_pos_int(max_age_seconds, "max_age_seconds")
    age_seconds = (now_utc - snapshot.generated_at).total_seconds()
    if age_seconds > limit:
        raise ExternalImportError(
            f"Snapshot {snapshot.section_id!r} is stale ({int(age_seconds)}s old > max {limit}s)"
        )


def import_external_snapshot(
    *, section_id: str, store: HistoryStore, clock: Clock,
    url: str | None = None, file_path: Path | None = None, traces_dir: Path | None = None,
    fetcher: HttpFetcher | None = None, timeout_seconds: float = 10.0,
    max_age_seconds: int | None = None, max_bytes: int | None = None,
) -> ExternalImportResult:
    safe_id = validate_section_id(section_id)
    if max_age_seconds is not None:
        require_pos_int(max_age_seconds, "max_age_seconds")
    if max_bytes is not None:
        require_pos_int(max_bytes, "max_bytes")
    raw = _load_snapshot_text(
        url=url, file_path=file_path, fetcher=fetcher, timeout_seconds=timeout_seconds, max_bytes=max_bytes
    )
    snapshot = _parse_external_snapshot(raw, safe_id)
    now_utc = clock.now_utc()
    _enforce_max_age(snapshot, now_utc, max_age_seconds)
    _import_referenced_traces(
        snapshot, store, url=url, file_path=file_path, traces_dir=traces_dir,
        fetcher=fetcher, timeout_seconds=timeout_seconds, max_bytes=max_bytes,
    )
    store.save_latest(replace(snapshot, history=()))
    added = sum(1 for pt in snapshot.history if store.append_history(safe_id, pt))
    store.write_meta(now_utc)
    return ExternalImportResult(
        snapshot.section_id, snapshot.status, snapshot.generated_at, added, len(snapshot.history) - added
    )
