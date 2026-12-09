"""Persistent content-hash cache, 30-day flip-rate audit log, and spend ledger.

User docs:
    Call `load_cache(cache_path)` and `save_cache(cache_path, state)` to persist
    `snapshots/code_review/cache.json` across nightly runs so unchanged modules
    incur zero LLM calls and preserve their original `evaluatedSha` permalinks.

Maintainer docs:
    Depends on `code_review.models`, `code_review.telemetry`, `forecast_common`,
    and `status_page.canonical_json`. Writes atomically via `atomic_write_text`.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

from code_review.models import CacheKey, ModuleReview
from code_review.telemetry import AuditRecord, SpendEntry
from forecast_common.clock import require_utc
from forecast_common.files import atomic_write_text
from forecast_common.validation import require_non_neg_int
from status_page import canonical_json

CACHE_SCHEMA_VERSION = 1
_AUDIT_RETENTION_DAYS = 90
_FLIP_WINDOW_DAYS = 30
_SPEND_RETENTION_DAYS = 90


@dataclass(frozen=True)
class CachedEvaluation:
    """One cached module review bound to its exact 5-tuple `CacheKey`."""

    key: CacheKey
    review: ModuleReview

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key.to_dict(), "review": self.review.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CachedEvaluation:
        return cls(CacheKey.from_dict(data["key"]), ModuleReview.from_dict(data["review"]))


@dataclass(frozen=True)
class ReviewCacheState:
    """Immutable persisted cache, flip-rate audit history, spend ledger, and grounding totals."""

    entries: Mapping[str, CachedEvaluation] = MappingProxyType({})
    audits: tuple[AuditRecord, ...] = ()
    spend: tuple[SpendEntry, ...] = ()
    grounded_citations: int = 0
    total_citations: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))
        object.__setattr__(self, "audits", tuple(self.audits))
        object.__setattr__(self, "spend", tuple(self.spend))
        require_non_neg_int(self.grounded_citations, "grounded_citations")
        require_non_neg_int(self.total_citations, "total_citations")

    def lookup(self, path: str, expected_key: CacheKey) -> ModuleReview | None:
        """Return cached `ModuleReview` only if its stored 5-tuple key matches `expected_key`."""
        entry = self.entries.get(path)
        if entry is None or entry.key != expected_key:
            return None
        return entry.review

    def monthly_spend_usd(self, now_utc: datetime) -> float:
        """Sum estimated USD spend for the current UTC calendar month."""
        now = require_utc(now_utc, "now_utc")
        total = sum(
            s.estimated_usd for s in self.spend
            if s.timestamp.year == now.year and s.timestamp.month == now.month
        )
        return round(total, 4)

    def flip_rate_30d(self, now_utc: datetime) -> tuple[float | None, int]:
        """Return `(flip_rate_pct, comparisons)` across rolling 30-day audit records."""
        cutoff = require_utc(now_utc, "now_utc") - timedelta(days=_FLIP_WINDOW_DAYS)
        recent = [a for a in self.audits if a.timestamp >= cutoff]
        if not recent:
            return None, 0
        flips = sum(1 for a in recent if a.flipped)
        return round((flips / len(recent)) * 100.0, 1), len(recent)

    def pruned(self, now_utc: datetime) -> ReviewCacheState:
        """Drop audit and spend records older than retention horizon."""
        now = require_utc(now_utc, "now_utc")
        audit_cut = now - timedelta(days=_AUDIT_RETENTION_DAYS)
        spend_cut = now - timedelta(days=_SPEND_RETENTION_DAYS)
        return ReviewCacheState(
            entries=self.entries,
            audits=tuple(a for a in self.audits if a.timestamp >= audit_cut),
            spend=tuple(s for s in self.spend if s.timestamp >= spend_cut),
            grounded_citations=self.grounded_citations,
            total_citations=self.total_citations,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": CACHE_SCHEMA_VERSION,
            "entries": {p: self.entries[p].to_dict() for p in sorted(self.entries)},
            "audits": [a.to_dict() for a in self.audits],
            "spend": [s.to_dict() for s in self.spend],
            "groundedCitations": self.grounded_citations,
            "totalCitations": self.total_citations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewCacheState:
        raw_entries = data.get("entries", {})
        if not isinstance(raw_entries, Mapping):
            raise ValueError("cache entries must be an object")
        entries = {str(path): CachedEvaluation.from_dict(val) for path, val in raw_entries.items()}
        audits = tuple(AuditRecord.from_dict(a) for a in data.get("audits", []))
        spend = tuple(SpendEntry.from_dict(s) for s in data.get("spend", []))
        return cls(
            entries=entries, audits=audits, spend=spend,
            grounded_citations=int(data.get("groundedCitations", 0)),
            total_citations=int(data.get("totalCitations", 0)),
        )


def load_cache(cache_path: Path) -> ReviewCacheState:
    """Load `cache.json` from disk, returning an empty `ReviewCacheState` if absent."""
    path = Path(cache_path)
    if not path.is_file():
        return ReviewCacheState()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Corrupted cache file at {path}: expected JSON object")
    return ReviewCacheState.from_dict(raw)


def save_cache(cache_path: Path, state: ReviewCacheState) -> None:
    """Atomically write `state` as canonical JSON to `cache_path`."""
    atomic_write_text(Path(cache_path), canonical_json(state.to_dict()) + "\n")
