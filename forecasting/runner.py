"""Active-forecaster resolver, weekend switch guard, live runner, and leak-free backfill.

User docs:
    Construct `ForecasterResolver(registry, artifact_store)` and
    `ActiveForecasterService(schedule_store, forecast_log, context_loader,
    resolver, clock)` to bootstrap the canonical baseline, switch the active
    forecaster on Pacific weekends without backdating across issued forecasts,
    issue live 5-minute forecasts (`issue_due_forecasts`), and run idempotent
    leak-free historical backfills (`backfill`).

Maintainer docs:
    Depends on `forecast_common.{clock,validation}`, `forecast_data`, and core
    `forecasting` modules (zero SQLite/DuckDB/status_page imports). Backfill
    bulk-loads contiguous target history into `InMemoryContextLoader` when all
    active forecasters have `include_children == False`, guaranteeing bit-exact
    zero-leakage equivalence with per-slot `ContextLoader.load_context` calls.
"""
from __future__ import annotations

from dataclasses import dataclass

from forecasting.base import Forecaster, ForecasterStore
from forecasting.boundaries import (
    ActiveForecasterEntry,
    ForecasterScheduleStore,
    ForecastLogStore,
)
from forecasting.canonical import ScheduleRuleError
from forecasting.registry import ForecasterRegistry


class ForecasterResolver:
    """Resolve and cache `Forecaster` instances from `ForecasterRegistry` or `ForecasterStore`."""

    def __init__(self, registry: ForecasterRegistry, artifact_store: ForecasterStore | None = None) -> None:
        if not isinstance(registry, ForecasterRegistry):
            raise TypeError(f"registry must be ForecasterRegistry, got {type(registry).__name__}")
        if artifact_store is not None and not isinstance(artifact_store, ForecasterStore):
            raise TypeError(f"artifact_store must implement ForecasterStore, got {type(artifact_store).__name__}")
        self._registry = registry
        self._artifact_store = artifact_store
        self._cache: dict[tuple[object, ...], Forecaster] = {}

    def _load_from_artifact(self, entry: ActiveForecasterEntry) -> Forecaster:
        assert entry.artifact_id is not None
        if self._artifact_store is None:
            raise ValueError(f"artifact_store is required to load artifact_id={entry.artifact_id!r}")
        loaded = self._artifact_store.load(entry.artifact_id)
        if loaded.manifest.model_name != entry.model_name or loaded.manifest.model_version != entry.model_version:
            raise ValueError(
                f"Artifact {entry.artifact_id!r} spec ({loaded.manifest.model_name}@{loaded.manifest.model_version}) "
                f"does not match entry ({entry.model_name}@{entry.model_version})"
            )
        return loaded.forecaster

    def resolve(self, entry: ActiveForecasterEntry) -> Forecaster:
        """Resolve `entry` to a validated `Forecaster` instance, caching by entry identity."""
        if not isinstance(entry, ActiveForecasterEntry):
            raise TypeError(f"entry must be ActiveForecasterEntry, got {type(entry).__name__}")
        key = (
            entry.effective_from_utc, entry.forecaster_id, entry.model_name,
            entry.model_version, entry.params, entry.artifact_id,
        )
        if key in self._cache:
            return self._cache[key]
        if entry.artifact_id is not None:
            forecaster = self._load_from_artifact(entry)
        else:
            forecaster = self._registry.create(entry.model_name, entry.params_dict)
            if forecaster.spec.version != entry.model_version:
                raise ValueError(
                    f"Model {entry.model_name!r} version mismatch: expected {entry.model_version!r}, "
                    f"got {forecaster.spec.version!r}"
                )
        self._cache[key] = forecaster
        return forecaster


@dataclass(frozen=True)
class IssueRunSummary:
    """Immutable counts emitted by `issue_due_forecasts` and `backfill`."""

    as_of_utc: int
    bootstrapped_entry: ActiveForecasterEntry | None
    checked_slots: int
    newly_issued: int
    skipped_existing: int
    skipped_no_active: int
    abstained_count: int
    per_series_issued: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "asOfUtc": self.as_of_utc,
            "bootstrapped": None if self.bootstrapped_entry is None else self.bootstrapped_entry.to_dict(),
            "checkedSlots": self.checked_slots,
            "newlyIssued": self.newly_issued,
            "skippedExisting": self.skipped_existing,
            "skippedNoActive": self.skipped_no_active,
            "abstainedCount": self.abstained_count,
            "perSeriesIssued": dict(self.per_series_issued),
        }


def switch_active_forecaster(
    schedule_store: ForecasterScheduleStore,
    forecast_log: ForecastLogStore,
    resolver: ForecasterResolver,
    entry: ActiveForecasterEntry,
) -> ActiveForecasterEntry:
    """Validate resolvability, monotonicity, and no-backdating, then append `entry`."""
    if not isinstance(entry, ActiveForecasterEntry):
        raise TypeError(f"entry must be ActiveForecasterEntry, got {type(entry).__name__}")
    resolver.resolve(entry)
    latest_entry = schedule_store.latest()
    if latest_entry is not None and entry.effective_from_utc <= latest_entry.effective_from_utc:
        raise ScheduleRuleError(
            f"effective_from_utc ({entry.effective_from_utc}) must be strictly after latest "
            f"({latest_entry.effective_from_utc})"
        )
    latest_origin = forecast_log.latest_origin_utc()
    if latest_origin is not None and entry.effective_from_utc <= latest_origin:
        raise ScheduleRuleError(
            f"effective_from_utc ({entry.effective_from_utc}) cannot backdate across already-issued "
            f"forecasts (latest_origin_utc={latest_origin})"
        )
    return schedule_store.append(entry)
