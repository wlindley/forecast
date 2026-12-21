from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forecast_common.clock import Clock
from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS, align_5m_floor, to_epoch_utc
from forecasting.base import ContextLoader, Forecaster, ForecasterStore
from forecasting.boundaries import (
    ActiveForecasterEntry, ForecasterScheduleStore, ForecastLogStore, IssuedForecastRecord,
)
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS, CANONICAL_HORIZON_SECONDS, CANONICAL_TARGET_QUANTILE,
    CanonicalSeriesTarget, ScheduleRuleError, previous_pacific_saturday_utc,
)
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import (
    Forecast, ForecastRequest, HistorySpec, SeriesRef, require_aligned_span, require_quantile,
)
from forecasting.registry import ForecasterRegistry


class ForecasterResolver:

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
    if not isinstance(entry, ActiveForecasterEntry):
        raise TypeError(f"entry must be ActiveForecasterEntry, got {type(entry).__name__}")
    forecaster = resolver.resolve(entry)
    ok, reason = forecaster.can_predict(entry.horizon_seconds)
    if not ok:
        raise ValueError(
            f"Forecaster {entry.forecaster_id!r} cannot predict horizon {entry.horizon_seconds}s: {reason}"
        )
    latest_entry = schedule_store.latest(horizon_seconds=entry.horizon_seconds)
    if latest_entry is not None and entry.effective_from_utc <= latest_entry.effective_from_utc:
        raise ScheduleRuleError(
            f"effective_from_utc ({entry.effective_from_utc}) must be strictly after latest "
            f"({latest_entry.effective_from_utc})"
        )
    latest_origin = forecast_log.latest_origin_utc(horizon_seconds=entry.horizon_seconds)
    if latest_origin is not None and entry.effective_from_utc <= latest_origin:
        raise ScheduleRuleError(
            f"effective_from_utc ({entry.effective_from_utc}) cannot backdate across already-issued "
            f"forecasts (latest_origin_utc={latest_origin})"
        )
    return schedule_store.append(entry)


_RECORD_CHUNK_SIZE = 500


@dataclass(frozen=True)
class _TargetWork:
    target: CanonicalSeriesTarget
    pending: tuple[tuple[int, ActiveForecasterEntry], ...]
    forecasters: Mapping[int, Forecaster]
    skipped_existing: int
    skipped_no_active: int


def _uses_children(forecasters: Mapping[int, Forecaster]) -> bool:
    return any(f.spec.history.include_children for f in forecasters.values())


def _build_shared_bulk_loader(
    context_loader: ContextLoader, work_items: Sequence[_TargetWork],
) -> InMemoryContextLoader | None:
    batchable = [w for w in work_items if w.pending and not _uses_children(w.forecasters)]
    if not batchable:
        return None
    min_origin = min(w.pending[0][0] for w in batchable)
    max_origin = max(w.pending[-1][0] for w in batchable)
    max_lb = max((f.spec.history.lookback_seconds for w in batchable for f in w.forecasters.values()), default=0)
    covs = tuple(sorted({c for w in batchable for f in w.forecasters.values() for c in f.spec.history.covariates}))
    bulk_end = max_origin + INTERVAL_SECONDS
    bulk_lb = min(bulk_end, (max_origin - min_origin) + max_lb) if max_lb > 0 else 0
    contexts = context_loader.load_contexts_batch(
        [w.target.series for w in batchable], max_origin, HistorySpec(bulk_lb, covariates=covs),
    )
    recs = [
        InMemorySeriesData(
            ctx.series, ctx.timezone, ctx.target.points, ctx.target.covariates,
            cohort_size=ctx.cohort_size, normalize_by_active_entities=ctx.normalize_by_active_entities,
        )
        for ctx in contexts.values()
    ]
    return InMemoryContextLoader(recs)


def _extract_predicted_kw(
    forecast: Forecast | None, resolved: SeriesRef, origin_utc: int, horizon_seconds: int, target_quantile: float, fc_id: str,
) -> float | None:
    if forecast is None:
        return None
    if not isinstance(forecast, Forecast):
        raise TypeError(f"predict() must return Forecast or None, got {type(forecast).__name__}")
    if (forecast.series, forecast.origin_utc, forecast.horizon_seconds, forecast.target_quantile) != (
        resolved, origin_utc, horizon_seconds, target_quantile
    ):
        raise ValueError(f"Forecast metadata mismatch for {fc_id} at origin={origin_utc}")
    return forecast.predicted_kw


def _predict_record(
    loader: ContextLoader, resolved: SeriesRef, series_id: str, origin_utc: int, entry: ActiveForecasterEntry,
    forecaster: Forecaster, *, horizon_seconds: int, target_quantile: float, issued_at_utc: int, is_backfill: bool,
) -> IssuedForecastRecord:
    can_ok, _ = forecaster.can_predict(horizon_seconds)
    if not can_ok:
        pred: float | None = None
    else:
        ctx = loader.load_context(resolved, origin_utc, forecaster.spec.history)
        req = ForecastRequest(origin_utc=origin_utc, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        pred = _extract_predicted_kw(
            forecaster.predict(ctx, req), resolved, origin_utc, horizon_seconds, target_quantile, entry.forecaster_id
        )
    return IssuedForecastRecord(
        series_id=series_id, origin_utc=origin_utc, horizon_seconds=horizon_seconds,
        target_quantile=target_quantile, forecaster_id=entry.forecaster_id,
        model_name=entry.model_name, model_version=entry.model_version,
        predicted_kw=pred, issued_at_utc=issued_at_utc, is_backfill=is_backfill,
    )


def _collect_pending_origins(
    schedule_store: ForecasterScheduleStore, existing: frozenset[int], origins: Sequence[int], horizon_seconds: int,
) -> tuple[list[tuple[int, ActiveForecasterEntry]], int, int]:
    pending: list[tuple[int, ActiveForecasterEntry]] = []
    skipped_existing = 0
    skipped_no_active = 0
    for origin_utc in origins:
        if origin_utc in existing:
            skipped_existing += 1
            continue
        active = schedule_store.active_at(origin_utc, horizon_seconds=horizon_seconds)
        if active is None:
            skipped_no_active += 1
            continue
        pending.append((origin_utc, active))
    return pending, skipped_existing, skipped_no_active


class ActiveForecasterService:

    def __init__(
        self, schedule_store: ForecasterScheduleStore, forecast_log: ForecastLogStore,
        context_loader: ContextLoader, resolver: ForecasterResolver, clock: Clock, *,
        targets: Sequence[CanonicalSeriesTarget] = CANONICAL_BENCHMARK_TARGETS,
        horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
    ) -> None:
        self._schedule_store, self._forecast_log = schedule_store, forecast_log
        self._context_loader, self._resolver, self._clock = context_loader, resolver, clock
        self._targets = tuple(targets)
        if not self._targets or not all(isinstance(t, CanonicalSeriesTarget) for t in self._targets):
            raise ValueError("targets must be a non-empty sequence of CanonicalSeriesTarget")
        if len({t.series_id for t in self._targets}) != len(self._targets):
            raise ValueError("targets must have unique series_id values")
        self._horizon_seconds = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
        self._target_quantile = require_quantile(target_quantile)

    @property
    def targets(self) -> tuple[CanonicalSeriesTarget, ...]:
        return self._targets

    @property
    def horizon_seconds(self) -> int:
        return self._horizon_seconds

    @property
    def target_quantile(self) -> float:
        return self._target_quantile

    def ensure_bootstrapped(
        self, bootstrap_days: int = 30, *, model_name: str = "persistence", model_version: str = "1",
        forecaster_id: str | None = None, reason: str = "Initial canonical baseline",
    ) -> ActiveForecasterEntry | None:
        days = require_pos_int(bootstrap_days, "bootstrap_days")
        if self._schedule_store.latest(horizon_seconds=self._horizon_seconds) is not None:
            return None
        now_epoch = to_epoch_utc(self._clock.now_utc())
        anchor = max(0, align_5m_floor(now_epoch) - days * 86400 - self._horizon_seconds)
        entry = ActiveForecasterEntry(
            effective_from_utc=previous_pacific_saturday_utc(anchor),
            forecaster_id=forecaster_id or f"{model_name}@{model_version}",
            model_name=model_name, model_version=model_version, recorded_at_utc=now_epoch, reason=reason,
            horizon_seconds=self._horizon_seconds,
        )
        forecaster = self._resolver.resolve(entry)
        ok, err = forecaster.can_predict(self._horizon_seconds)
        if not ok:
            raise ValueError(f"Bootstrap model {entry.forecaster_id!r} cannot predict {self._horizon_seconds}s: {err}")
        return self._schedule_store.append(entry)

    def switch(self, entry: ActiveForecasterEntry) -> ActiveForecasterEntry:
        if not isinstance(entry, ActiveForecasterEntry):
            raise TypeError(f"entry must be ActiveForecasterEntry, got {type(entry).__name__}")
        if entry.horizon_seconds != self._horizon_seconds:
            raise ValueError(
                f"Entry horizon_seconds ({entry.horizon_seconds}) != service horizon_seconds ({self._horizon_seconds})"
            )
        return switch_active_forecaster(self._schedule_store, self._forecast_log, self._resolver, entry)

    def _prepare_target_work(self, target: CanonicalSeriesTarget, origins: Sequence[int]) -> _TargetWork:
        if not origins:
            return _TargetWork(target, (), {}, 0, 0)
        existing = self._forecast_log.existing_origins(
            target.series_id, origins[0], origins[-1],
            horizon_seconds=self._horizon_seconds, target_quantile=self._target_quantile,
        )
        pending, skipped_existing, skipped_no_active = _collect_pending_origins(
            self._schedule_store, existing, origins, self._horizon_seconds,
        )
        forecasters = {e.effective_from_utc: self._resolver.resolve(e) for _, e in pending}
        return _TargetWork(target, tuple(pending), forecasters, skipped_existing, skipped_no_active)

    def _issue_target_work(
        self, work: _TargetWork, bulk_loader: InMemoryContextLoader | None, *, is_backfill: bool, issued_at_utc: int,
    ) -> tuple[int, int, int, int]:
        if not work.pending:
            return (0, work.skipped_existing, work.skipped_no_active, 0)
        loader: ContextLoader = (
            bulk_loader if bulk_loader is not None and not _uses_children(work.forecasters) else self._context_loader
        )
        resolved = loader.resolve_series(work.target.series)
        inserted, abstained = 0, 0
        for idx in range(0, len(work.pending), _RECORD_CHUNK_SIZE):
            chunk = [
                _predict_record(
                    loader, resolved, work.target.series_id, origin_utc, entry, work.forecasters[entry.effective_from_utc],
                    horizon_seconds=self._horizon_seconds, target_quantile=self._target_quantile,
                    issued_at_utc=issued_at_utc, is_backfill=is_backfill,
                )
                for origin_utc, entry in work.pending[idx:idx + _RECORD_CHUNK_SIZE]
            ]
            inserted += self._forecast_log.record_many(chunk)
            abstained += sum(1 for r in chunk if r.abstained)
        return (inserted, work.skipped_existing, work.skipped_no_active, abstained)

    def _issue_for_range(
        self, start_origin: int, end_origin: int, *, is_backfill: bool, allow_bulk: bool,
        bootstrapped_entry: ActiveForecasterEntry | None = None,
    ) -> IssueRunSummary:
        now_epoch = to_epoch_utc(self._clock.now_utc())
        as_of_utc = align_5m_floor(now_epoch)
        origins = tuple(range(start_origin, end_origin + 1, INTERVAL_SECONDS)) if start_origin <= end_origin else ()
        work_items = [self._prepare_target_work(target, origins) for target in self._targets]
        bulk_loader = _build_shared_bulk_loader(self._context_loader, work_items) if allow_bulk else None
        total_new, total_skip_exist, total_skip_none, total_abstained = 0, 0, 0, 0
        per_series: list[tuple[str, int]] = []
        for work in work_items:
            new_n, exist_n, none_n, abs_n = self._issue_target_work(
                work, bulk_loader, is_backfill=is_backfill, issued_at_utc=now_epoch,
            )
            total_new, total_skip_exist = total_new + new_n, total_skip_exist + exist_n
            total_skip_none, total_abstained = total_skip_none + none_n, total_abstained + abs_n
            per_series.append((work.target.series_id, new_n))
        return IssueRunSummary(
            as_of_utc=as_of_utc, bootstrapped_entry=bootstrapped_entry, checked_slots=len(origins) * len(self._targets),
            newly_issued=total_new, skipped_existing=total_skip_exist, skipped_no_active=total_skip_none,
            abstained_count=total_abstained, per_series_issued=tuple(per_series),
        )

    def issue_due_forecasts(self, lookback_minutes: int = 60, *, is_backfill: bool = False) -> IssueRunSummary:
        mins = require_pos_int(lookback_minutes, "lookback_minutes")
        as_of_utc = align_5m_floor(to_epoch_utc(self._clock.now_utc()))
        start_origin = align_5m_floor(max(0, as_of_utc - mins * 60))
        return self._issue_for_range(start_origin, as_of_utc, is_backfill=is_backfill, allow_bulk=True)

    def backfill(self, days: int = 30, *, bootstrap: bool = True) -> IssueRunSummary:
        day_count = require_pos_int(days, "days")
        boot = self.ensure_bootstrapped(bootstrap_days=day_count) if bootstrap else None
        as_of_utc = align_5m_floor(to_epoch_utc(self._clock.now_utc()))
        start_origin = max(0, as_of_utc - day_count * 86400 - self._horizon_seconds)
        return self._issue_for_range(start_origin, as_of_utc, is_backfill=True, allow_bulk=True, bootstrapped_entry=boot)
