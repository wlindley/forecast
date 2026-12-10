"""Graceful reader for optional `snapshots/mutation/latest.json` snapshots.

User docs:
    Call `load_mutation_summary(history_store, now_utc)` from
    `CodeQualityCollector` to read rotating mutation testing results without
    failing when the snapshot is absent (`pending`) or corrupt (`unavailable`).

Maintainer docs:
    Depends on `forecast_common.{clock,validation}`, `status_page.history_store`,
    and `status_page.code_quality_models`. Zero dependency on `mutation_testing`
    so the Band-1 -> Band-2 layer boundary stays strictly one-way.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from forecast_common.clock import format_iso_utc
from forecast_common.validation import (
    require_finite_float, require_non_empty_str, require_non_neg_int, require_pos_int,
)
from status_page.code_quality_models import (
    MutationModuleSummary, MutationSummary, SurvivingMutantSummary,
)
from status_page.history_store import HistoryStore, HistoryStoreError

DEFAULT_MUTATION_STALE_SECONDS = 48 * 3600
_MAX_SURVIVORS = 10


def _opt_pct(raw: object, name: str) -> float | None:
    if raw is None:
        return None
    val = require_finite_float(raw, name)
    if val < 0.0 or val > 100.0:
        raise ValueError(f"{name} must be within [0, 100], got {raw!r}")
    return round(val, 1)


def _parse_module(raw: Mapping[str, Any]) -> MutationModuleSummary:
    raw_surv = raw.get("survivors", ())
    if not isinstance(raw_surv, (list, tuple)):
        raise ValueError("survivors must be a sequence")
    survivors = tuple(
        SurvivingMutantSummary(
            line=require_pos_int(item["line"], "line"),
            operator=require_non_empty_str(item["operator"], "operator", trimmed=True),
            summary=require_non_empty_str(item["summary"], "summary", trimmed=True),
        )
        for item in raw_surv[:_MAX_SURVIVORS]
        if isinstance(item, Mapping)
    )
    killed = require_non_neg_int(raw["killed"], "killed")
    survived = require_non_neg_int(raw["survived"], "survived")
    timeout = require_non_neg_int(raw["timeout"], "timeout")
    total = require_non_neg_int(raw.get("total", killed + survived + timeout), "total")
    return MutationModuleSummary(
        require_non_empty_str(raw["path"], "path", trimmed=True),
        require_non_empty_str(raw["package"], "package", trimmed=True),
        require_non_empty_str(raw["evaluatedSha"], "evaluatedSha", trimmed=True),
        require_non_empty_str(raw["evaluatedAt"], "evaluatedAt", trimmed=True),
        killed, survived, timeout, total, _opt_pct(raw.get("mutationScorePct"), "mutationScorePct"), survivors,
    )


def _parse_payload(payload: Mapping[str, Any], generated_at: datetime, now_utc: datetime, stale_after_seconds: int) -> MutationSummary:
    raw_modules = payload.get("modules", ())
    if not isinstance(raw_modules, (list, tuple)):
        raise ValueError("modules must be a sequence")
    modules = sorted(
        (_parse_module(item) for item in raw_modules if isinstance(item, Mapping)),
        key=lambda m: (m.mutation_score_pct if m.mutation_score_pct is not None else 101.0, -m.survived, m.path),
    )
    eligible = require_non_neg_int(payload["eligibleModuleCount"], "eligibleModuleCount")
    measured = require_non_neg_int(payload.get("measuredModuleCount", len(modules)), "measuredModuleCount")
    coverage_pct = round(min(100.0, (measured / eligible) * 100.0), 1) if eligible > 0 else None
    status = "stale" if max(0.0, (now_utc - generated_at).total_seconds()) > stale_after_seconds else "ok"
    raw_elapsed = payload.get("elapsedSeconds")
    elapsed = round(max(0.0, require_finite_float(raw_elapsed, "elapsedSeconds")), 2) if raw_elapsed is not None else None
    return MutationSummary(
        True, status, None, format_iso_utc(now_utc), format_iso_utc(generated_at),
        require_non_empty_str(payload["toolName"], "toolName", trimmed=True),
        require_non_empty_str(payload["toolVersion"], "toolVersion", trimmed=True),
        eligible, measured, coverage_pct,
        require_non_neg_int(payload.get("modulesEvaluatedNow", 0), "modulesEvaluatedNow"),
        elapsed, bool(payload.get("timeBudgetReached", False)),
        require_non_neg_int(payload["totalKilled"], "totalKilled"),
        require_non_neg_int(payload["totalSurvived"], "totalSurvived"),
        require_non_neg_int(payload["totalTimeout"], "totalTimeout"),
        require_non_neg_int(payload["totalMutants"], "totalMutants"),
        _opt_pct(payload.get("overallMutationScorePct"), "overallMutationScorePct"),
        tuple(modules),
    )


def load_mutation_summary(
    history_store: HistoryStore,
    now_utc: datetime,
    *,
    stale_after_seconds: int = DEFAULT_MUTATION_STALE_SECONDS,
) -> MutationSummary:
    """Load optional `snapshots/mutation/latest.json`, degrading cleanly on absence/error."""
    as_of = format_iso_utc(now_utc)
    try:
        snapshot = history_store.load_latest("mutation")
    except HistoryStoreError as exc:
        return MutationSummary.unavailable_state("unavailable", f"Corrupt mutation snapshot: {exc}", as_of)
    if snapshot is None:
        return MutationSummary.unavailable_state("pending", "Awaiting first nightly mutation testing run.", as_of)
    try:
        return _parse_payload(snapshot.payload, snapshot.generated_at, now_utc, stale_after_seconds)
    except (KeyError, TypeError, ValueError) as exc:
        return MutationSummary.unavailable_state("unavailable", f"Corrupt mutation snapshot: {exc}", as_of)
