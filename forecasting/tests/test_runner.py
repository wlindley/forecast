from __future__ import annotations

import unittest
from collections.abc import Sequence
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from forecast_common.testing import FakeClock
from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import ContextLoader, Forecaster, validate_predict_inputs
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.boundaries import ActiveForecasterEntry
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS, CANONICAL_HORIZON_SECONDS, ScheduleRuleError, previous_pacific_saturday_utc,
)
from forecasting.forecast_log import InMemoryForecastLogStore
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import (
    ArtifactProvenance, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistoryPoint, HistorySpec, SeriesRef,
)
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.runner import ActiveForecasterService, ForecasterResolver
from forecasting.schedule_store import InMemoryForecasterScheduleStore

_PT = ZoneInfo("America/Los_Angeles")
_SAT1 = int(datetime(2026, 11, 7, 0, 0, tzinfo=_PT).timestamp())
_SUN1 = int(datetime(2026, 11, 8, 12, 0, tzinfo=_PT).timestamp())
_SAT2 = int(datetime(2026, 11, 14, 0, 0, tzinfo=_PT).timestamp())
_HP = SeriesRef("heatpump", "fleet_total")
_NZ = SeriesRef("nz_emi", "total", key="NZ")


class OffsetForecaster(Forecaster):

    def __init__(self, *, offset_kw: float = 0.0, include_children: bool = False, version: str = "1") -> None:
        self._offset_kw = float(offset_kw)
        self._spec = ForecasterSpec(
            name="offset_model", version=version,
            history=HistorySpec(lookback_seconds=3600, include_children=include_children),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        return Forecast(
            series=context.series, origin_utc=request.origin_utc, horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile, predicted_kw=latest.load_kw + self._offset_kw,
            model_name=self._spec.name, model_version=self._spec.version,
        )


class CountingContextLoader(ContextLoader):

    def __init__(self, inner: ContextLoader) -> None:
        self._inner = inner
        self.load_context_calls = 0
        self.load_contexts_batch_calls = 0

    def resolve_series(self, ref: SeriesRef) -> SeriesRef: return self._inner.resolve_series(ref)

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        return self._inner.list_series(source, level, cohort_before_utc=cohort_before_utc)

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
        self.load_context_calls += 1
        return self._inner.load_context(series, as_of_utc, history_spec)

    def load_contexts_batch(
        self, series_refs: Sequence[SeriesRef], as_of_utc: int, history_spec: HistorySpec,
    ) -> dict[SeriesRef, ForecastContext]:
        self.load_contexts_batch_calls += 1
        return {self.resolve_series(ref): self.load_context(ref, as_of_utc, history_spec) for ref in series_refs}

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        return self._inner.load_actual(series, target_utc)


def _make_loader(start_utc: int, steps: int) -> InMemoryContextLoader:
    hp_pts = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 500.0 + (i % 17) * 3.0, 700) for i in range(steps))
    nz_pts = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 4000.0 + (i % 13) * 10.0, 172) for i in range(steps))
    reg_pts = tuple(HistoryPoint(start_utc + i * INTERVAL_SECONDS, 90.0 + (i % 7) * 2.0, 4) for i in range(steps))
    return InMemoryContextLoader([
        InMemorySeriesData(
            t.series,
            "UTC" if t.series.source == "heatpump" else "Pacific/Auckland",
            hp_pts if t.series == _HP else (nz_pts if t.series == _NZ else reg_pts),
        )
        for t in CANONICAL_BENCHMARK_TARGETS
    ])


def _build_offset(params: dict[str, object], *, include_children: bool) -> Forecaster:
    raw = params.get("offset_kw", 0.0)
    assert isinstance(raw, (int, float)) and not isinstance(raw, bool)
    return OffsetForecaster(offset_kw=float(raw), include_children=include_children)


def _registry_with_offset(*, include_children: bool = False) -> ForecasterRegistry:
    reg = default_registry()
    reg.register(OffsetForecaster(include_children=include_children).spec, lambda p: _build_offset(dict(p), include_children=include_children))
    return reg


class ForecasterResolverTest(unittest.TestCase):
    def test_resolves_registry_caches_and_rejects_mismatches(self) -> None:
        reg = default_registry()
        resolver = ForecasterResolver(reg)
        entry = ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1", params=(("max_staleness_seconds", 1800),))
        first = resolver.resolve(entry)
        self.assertIsInstance(first, PersistenceForecaster)
        self.assertIs(resolver.resolve(entry), first)

        with self.assertRaises(KeyError):
            resolver.resolve(ActiveForecasterEntry(_SAT1, "missing@1", "missing", "1"))
        with self.assertRaises(ValueError):
            resolver.resolve(ActiveForecasterEntry(_SAT1, "persistence@2", "persistence", "2"))
        with self.assertRaises(ValueError):
            resolver.resolve(ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1", artifact_id="art-1"))

    def test_resolves_artifact_backed_entry_and_verifies_spec(self) -> None:
        reg = default_registry()
        art_store = InMemoryForecasterStore(reg)
        prov = ArtifactProvenance("art-p1", (_HP,), _SAT1, CANONICAL_HORIZON_SECONDS, 0.999, _SAT1)
        art_store.save(PersistenceForecaster(max_staleness_seconds=900), prov)
        resolver = ForecasterResolver(reg, art_store)

        entry = ActiveForecasterEntry(_SAT1, "p-art@1", "persistence", "1", artifact_id="art-p1")
        loaded = resolver.resolve(entry)
        self.assertIsInstance(loaded, PersistenceForecaster)
        with self.assertRaises(ValueError):
            resolver.resolve(ActiveForecasterEntry(_SAT1, "bad@2", "persistence", "2", artifact_id="art-p1"))


class ActiveForecasterServiceTest(unittest.TestCase):
    def test_bootstrap_switch_and_backdating_guard(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SUN1 + 3600, tz=timezone.utc))
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        svc = ActiveForecasterService(sched, flog, _make_loader(_SAT1 - 7200, 500), ForecasterResolver(_registry_with_offset()), clock)
        boot = svc.ensure_bootstrapped(bootstrap_days=2)
        assert boot is not None
        expected_sat = previous_pacific_saturday_utc((_SUN1 + 3600) - 2 * 86400 - CANONICAL_HORIZON_SECONDS)
        self.assertEqual((boot.effective_from_utc, boot.forecaster_id), (expected_sat, "persistence@1"))
        self.assertIsNone(svc.ensure_bootstrapped(bootstrap_days=2))
        self.assertGreater(svc.issue_due_forecasts(lookback_minutes=30).newly_issued, 0)
        with self.assertRaises(ScheduleRuleError):
            svc.switch(ActiveForecasterEntry(_SUN1, "offset@1", "offset_model", "1", params=(("offset_kw", 25.0),)))
        with self.assertRaises(KeyError):
            svc.switch(ActiveForecasterEntry(_SAT2, "unknown@1", "unknown", "1"))
        future = ActiveForecasterEntry(_SAT2, "offset@1", "offset_model", "1", params=(("offset_kw", 25.0),), reason="Promote")
        self.assertEqual(svc.switch(future), future)
        self.assertEqual(sched.latest(), future)
        self.assertEqual((len(svc.targets), svc.horizon_seconds, svc.target_quantile), (len(CANONICAL_BENCHMARK_TARGETS), CANONICAL_HORIZON_SECONDS, 0.999))
        with self.assertRaises(ScheduleRuleError):
            svc.switch(ActiveForecasterEntry(_SAT2, "offset@1b", "offset_model", "1"))
        with self.assertRaises(ValueError):
            ActiveForecasterService(sched, flog, _make_loader(_SAT1, 2), ForecasterResolver(default_registry()), clock, targets=())

    def test_issue_due_forecasts_skips_existing_no_active_and_records_abstentions(self) -> None:
        clock = FakeClock(datetime.fromtimestamp(_SAT1 + 600, tz=timezone.utc))
        empty = InMemoryContextLoader([
            InMemorySeriesData(t.series, "UTC" if t.series.source == "heatpump" else "Pacific/Auckland", ())
            for t in CANONICAL_BENCHMARK_TARGETS
        ])
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        sched.append(ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1"))
        svc = ActiveForecasterService(sched, flog, empty, ForecasterResolver(default_registry()), clock)
        n = len(CANONICAL_BENCHMARK_TARGETS)
        res = svc.issue_due_forecasts(lookback_minutes=20)
        self.assertEqual((res.skipped_no_active, res.newly_issued, res.abstained_count), (2 * n, 3 * n, 3 * n))
        repeat = svc.issue_due_forecasts(lookback_minutes=20)
        self.assertEqual((repeat.newly_issued, repeat.skipped_existing), (0, 3 * n))

    def test_issue_due_forecasts_uses_bulk_loader_for_multi_slot_window(self) -> None:
        end_utc = _SAT1 + 3600
        clock = FakeClock(datetime.fromtimestamp(end_utc, tz=timezone.utc))
        counter = CountingContextLoader(_make_loader(_SAT1 - 7200, 100))
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        sched.append(ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1"))
        svc = ActiveForecasterService(sched, flog, counter, ForecasterResolver(default_registry()), clock)
        res = svc.issue_due_forecasts(lookback_minutes=60)
        self.assertGreater(res.newly_issued, len(CANONICAL_BENCHMARK_TARGETS))
        self.assertEqual(counter.load_contexts_batch_calls, 1)
        self.assertEqual(counter.load_context_calls, len(CANONICAL_BENCHMARK_TARGETS))
        clock.advance(seconds=INTERVAL_SECONDS)
        next_res = svc.issue_due_forecasts(lookback_minutes=60)
        self.assertEqual(next_res.newly_issued, len(CANONICAL_BENCHMARK_TARGETS))
        self.assertEqual(counter.load_contexts_batch_calls, 2)

    def test_backfill_bulk_matches_per_slot_bit_for_bit_with_mid_window_switch(self) -> None:
        end_utc = _SUN1 + 3600
        start_data = _SAT1 - 7200
        steps = (end_utc - start_data) // INTERVAL_SECONDS + 1
        clock = FakeClock(datetime.fromtimestamp(end_utc, tz=timezone.utc))
        reg = _registry_with_offset()
        entries = (
            ActiveForecasterEntry(_SAT1, "persistence@1", "persistence", "1"),
            ActiveForecasterEntry(_SUN1, "offset@1", "offset_model", "1", params=(("offset_kw", 42.5),)),
        )
        bulk_counter = CountingContextLoader(_make_loader(start_data, steps))
        bulk_sched, bulk_log = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        slot_counter = CountingContextLoader(_make_loader(start_data, steps))
        slot_sched, slot_log = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        for e in entries:
            bulk_sched.append(e)
            slot_sched.append(e)
        bulk_svc = ActiveForecasterService(bulk_sched, bulk_log, bulk_counter, ForecasterResolver(reg), clock)
        slot_svc = ActiveForecasterService(
            slot_sched, slot_log, slot_counter, ForecasterResolver(_registry_with_offset(include_children=True)), clock
        )
        self.assertGreater(bulk_svc.backfill(days=1, bootstrap=False).newly_issued, 0)
        self.assertEqual(bulk_counter.load_context_calls, len(CANONICAL_BENCHMARK_TARGETS))
        slot_svc.backfill(days=1, bootstrap=False)
        self.assertGreater(slot_counter.load_context_calls, len(CANONICAL_BENCHMARK_TARGETS))

        for target in CANONICAL_BENCHMARK_TARGETS:
            b_recs = bulk_log.read_by_target_range(target.series_id, 0, end_utc + CANONICAL_HORIZON_SECONDS)
            s_recs = slot_log.read_by_target_range(target.series_id, 0, end_utc + CANONICAL_HORIZON_SECONDS)
            self.assertEqual(b_recs, s_recs)
            before = [r for r in b_recs if r.origin_utc < _SUN1]
            after = [r for r in b_recs if r.origin_utc >= _SUN1]
            self.assertTrue(before and all(r.forecaster_id == "persistence@1" for r in before))
            self.assertTrue(after and all(r.forecaster_id == "offset@1" for r in after))
        self.assertEqual(bulk_svc.backfill(days=1, bootstrap=False).newly_issued, 0)

    def test_multi_horizon_isolation_and_can_predict_guards(self) -> None:
        from forecasting.canonical import HORIZON_1M_SECONDS, HORIZON_1W_SECONDS

        clock = FakeClock(datetime.fromtimestamp(_SUN1 + 3600, tz=timezone.utc))
        sched, flog = InMemoryForecasterScheduleStore(), InMemoryForecastLogStore()
        loader = _make_loader(_SAT1 - 7200, 500)
        resolver = ForecasterResolver(default_registry())
        svc_1h = ActiveForecasterService(sched, flog, loader, resolver, clock, horizon_seconds=CANONICAL_HORIZON_SECONDS)
        svc_1w = ActiveForecasterService(sched, flog, loader, resolver, clock, horizon_seconds=HORIZON_1W_SECONDS)
        svc_1m = ActiveForecasterService(sched, flog, loader, resolver, clock, horizon_seconds=HORIZON_1M_SECONDS)

        b1h = svc_1h.ensure_bootstrapped(bootstrap_days=1)
        b1w = svc_1w.ensure_bootstrapped(bootstrap_days=1)
        assert b1h is not None and b1w is not None
        self.assertEqual((b1h.horizon_seconds, b1w.horizon_seconds), (CANONICAL_HORIZON_SECONDS, HORIZON_1W_SECONDS))
        self.assertGreater(svc_1h.issue_due_forecasts(lookback_minutes=15).newly_issued, 0)
        self.assertGreater(svc_1w.issue_due_forecasts(lookback_minutes=15).newly_issued, 0)

        with self.assertRaises(ValueError):
            svc_1w.switch(ActiveForecasterEntry(_SAT2, "persistence@1", "persistence", "1", horizon_seconds=CANONICAL_HORIZON_SECONDS))
        with self.assertRaises(ValueError):
            svc_1m.switch(ActiveForecasterEntry(_SAT2, "diurnal_ratio@1", "diurnal_ratio", "1", horizon_seconds=HORIZON_1M_SECONDS))
        with self.assertRaises(ValueError):
            svc_1m.ensure_bootstrapped(bootstrap_days=1, model_name="diurnal_ratio")


if __name__ == "__main__":
    unittest.main()
