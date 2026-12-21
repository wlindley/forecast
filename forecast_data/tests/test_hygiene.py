from __future__ import annotations

import unittest
from datetime import date

import duckdb

from forecast_data.hygiene import (
    BatchFailurePolicy,
    CleanerRuleReport,
    LoadBoundsCleaner,
    ObservationCleaner,
    SeriesGuard,
    SourceHygienePolicy,
    SourceHygieneReport,
    SqlFragment,
    SqlPredicate,
    TrailingCoverageGuard,
    combine_violation_predicates,
    wrap_guarded_5m_sql,
)
from forecast_data.models import (
    Observation,
    Quality,
    SourceBatch,
    SourceSpec,
    clean_batch,
    clean_observation,
)

T0 = 1764892800


class _EntityBlockCleaner(ObservationCleaner):

    def __init__(self, blocked_entity: str, *, rule_name: str = "blocked_entity") -> None:
        self._blocked, self._name = blocked_entity, rule_name

    @property
    def name(self) -> str:
        return self._name

    def is_valid_load(self, load_kw: float, *, entity_id: str = "", timestamp_utc: int = 0) -> bool:
        del load_kw, timestamp_utc
        return entity_id != self._blocked


class _MinEntitiesGuard(SeriesGuard):

    def __init__(self, min_active: int, *, level: str = "fleet_total", rule_name: str = "min_active") -> None:
        self._min_active, self._level, self._name = min_active, level, rule_name

    @property
    def name(self) -> str:
        return self._name

    def applies_to_level(self, level: str) -> bool:
        return level == self._level

    def scan_padding_seconds(self, level: str) -> int:
        del level
        return 0

    def build_cte_body(self, input_cte: str, *, include_group_key: bool, interval_seconds: int) -> SqlFragment:
        del interval_seconds
        grp = "group_key, " if include_group_key else ""
        sql = (
            f"SELECT timestamp_utc, {grp}"
            f"CASE WHEN active_entities < ? THEN NULL ELSE load_kw END AS load_kw, active_entities FROM {input_cte}"
        )
        return SqlFragment(sql, (self._min_active,))


class HygienePrimitivesTest(unittest.TestCase):
    def test_load_bounds_cleaner_validates_bounds_and_builds_sql_predicates(self) -> None:
        both = LoadBoundsCleaner(min_load_kw=-0.1, max_load_kw=25.0)
        self.assertEqual(both.name, "load_bounds")
        self.assertTrue(all(both.is_valid_load(v) for v in (-0.1, 0.0, 25.0)))
        self.assertTrue(all(not both.is_valid_load(v) for v in (-0.11, 25.01, float("nan"), float("inf"))))
        self.assertEqual(
            both.sql_violation_predicate(),
            SqlPredicate("NOT is_missing AND (load_kw < ? OR load_kw > ?)", (-0.1, 25.0)),
        )
        lo_only = LoadBoundsCleaner(min_load_kw=0.0, rule_name="non_negative")
        self.assertTrue(lo_only.is_valid_load(1000.0) and not lo_only.is_valid_load(-0.01))
        self.assertEqual(lo_only.sql_violation_predicate(), SqlPredicate("NOT is_missing AND load_kw < ?", (0.0,)))
        hi_only = LoadBoundsCleaner(max_load_kw=100.0, rule_name="cap_100")
        self.assertTrue(hi_only.is_valid_load(-50.0) and not hi_only.is_valid_load(100.1))
        self.assertEqual(hi_only.sql_violation_predicate(), SqlPredicate("NOT is_missing AND load_kw > ?", (100.0,)))
        with self.assertRaises(ValueError):
            LoadBoundsCleaner()
        with self.assertRaises(ValueError):
            LoadBoundsCleaner(min_load_kw=10.0, max_load_kw=5.0)
        with self.assertRaises(ValueError):
            LoadBoundsCleaner(min_load_kw=float("nan"))

    def test_batch_failure_policy_thresholds_and_validation(self) -> None:
        policy = BatchFailurePolicy(min_items=10, max_failure_ratio=0.15)
        self.assertFalse(policy.exceeds_threshold(9, 9))
        self.assertFalse(policy.exceeds_threshold(10, 0))
        self.assertFalse(policy.exceeds_threshold(20, 3))
        self.assertTrue(policy.exceeds_threshold(20, 4))
        self.assertTrue(policy.exceeds_threshold(10, 2))
        for bad in ((0, 0.15), (10, -0.01), (10, 1.01)):
            with self.assertRaises(ValueError):
                BatchFailurePolicy(min_items=bad[0], max_failure_ratio=bad[1])

    def test_trailing_coverage_guard_validation_and_chained_sql_execution(self) -> None:
        guard = TrailingCoverageGuard(levels=("fleet_total",), window_seconds=3600, min_coverage_ratio=0.85, min_reference_entities=10)
        self.assertEqual((guard.name, guard.applies_to_level("fleet_total"), guard.applies_to_level("entity")), ("trailing_coverage", True, False))
        self.assertEqual((guard.scan_padding_seconds("fleet_total"), guard.scan_padding_seconds("entity")), (3600, 0))
        with self.assertRaises(ValueError):
            TrailingCoverageGuard(levels=())
        with self.assertRaises(ValueError):
            TrailingCoverageGuard(levels=("fleet_total", "fleet_total"))
        with self.assertRaises(ValueError):
            TrailingCoverageGuard(min_coverage_ratio=0.0)
        with self.assertRaises(ValueError):
            TrailingCoverageGuard(min_reference_entities=0)

        con = duckdb.connect(":memory:")
        try:
            con.execute("CREATE TABLE agg (timestamp_utc BIGINT, group_key VARCHAR, load_kw DOUBLE, active_entities BIGINT)")
            con.executemany("INSERT INTO agg VALUES (?, ?, ?, ?)", [
                (T0, "fleet_total", 100.0, 20),
                (T0 + 300, "fleet_total", 10.0, 2),
                (T0 + 600, "fleet_total", 90.0, 18),
                (T0 + 900, "fleet_total", 85.0, 17),
            ])
            base_sql = "SELECT timestamp_utc, group_key, load_kw, active_entities FROM agg WHERE timestamp_utc >= ? AND timestamp_utc < ?"
            sql, params = wrap_guarded_5m_sql(
                base_sql, [T0, T0 + 1200], (guard, _MinEntitiesGuard(18)), T0 + 300, T0 + 1200,
                include_group_key=True, interval_seconds=300,
            )
            rows = con.execute(sql + " ORDER BY timestamp_utc", params).fetchall()
            self.assertEqual(rows, [
                (T0 + 300, "fleet_total", None, 2),
                (T0 + 600, "fleet_total", 90.0, 18),
                (T0 + 900, "fleet_total", None, 17),
            ])
        finally:
            con.close()

    def test_policy_composition_predicates_and_model_cleaning(self) -> None:
        c1 = LoadBoundsCleaner(min_load_kw=-0.1, max_load_kw=25.0, rule_name="bounds")
        c2 = LoadBoundsCleaner(max_load_kw=20.0, rule_name="tight_cap")
        self.assertEqual(
            combine_violation_predicates((c1, c2)),
            SqlPredicate("(NOT is_missing AND (load_kw < ? OR load_kw > ?)) OR (NOT is_missing AND load_kw > ?)", (-0.1, 25.0, 20.0)),
        )
        self.assertIsNone(combine_violation_predicates(()))
        self.assertIsNone(combine_violation_predicates((c1, _EntityBlockCleaner("bad"))))

        policy = SourceHygienePolicy(
            observation_cleaners=(c1, _EntityBlockCleaner("bad")),
            series_guards=(TrailingCoverageGuard(levels=("fleet_total",), window_seconds=1800),),
            poll_failure_policy=BatchFailurePolicy(10, 0.15),
        )
        self.assertEqual((policy.series_scan_padding_seconds("fleet_total"), policy.series_scan_padding_seconds("entity")), (1800, 0))
        o_ok = Observation(T0, "heatpump", "good", 2.5, False, Quality.LIVE)
        o_oob = Observation(T0, "heatpump", "good", 99.0, False, Quality.LIVE)
        o_blk = Observation(T0, "heatpump", "bad", 1.0, False, Quality.LIVE)
        o_miss = Observation(T0, "heatpump", "good", None, True, Quality.LIVE)
        self.assertEqual(clean_observation(o_ok, policy), o_ok)
        self.assertEqual(clean_observation(o_oob, policy), Observation(T0, "heatpump", "good", None, True, Quality.LIVE))
        self.assertEqual(clean_observation(o_blk, policy), Observation(T0, "heatpump", "bad", None, True, Quality.LIVE))
        self.assertEqual(clean_observation(o_miss, policy), o_miss)
        self.assertEqual([o.is_missing for o in clean_batch(SourceBatch((o_ok, o_oob, o_blk)), policy).observations], [False, True, True])
        self.assertEqual(SourceSpec("demo", "Demo", "UTC", date(2026, 1, 1), hygiene=policy).hygiene, policy)
        self.assertEqual(SourceHygieneReport("demo", True, ("bounds",), 2, 0, 3, 1, (CleanerRuleReport("bounds", 4),)).total_rows_flagged, 4)
        with self.assertRaises(ValueError):
            SourceHygienePolicy(observation_cleaners=(c1, LoadBoundsCleaner(min_load_kw=0.0, rule_name="bounds")))
        with self.assertRaises(TypeError):
            SourceHygienePolicy(observation_cleaners=("invalid",))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SourceSpec("demo", "Demo", "UTC", date(2026, 1, 1), hygiene="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SourceSpec("demo", "Demo", "UTC", date(2026, 1, 1), default_normalize_by_active_entities="yes")  # type: ignore[arg-type]

    def test_source_spec_normalization_defaults_and_nz_region_guard(self) -> None:
        from forecast_data.sources.heatpump import HEATPUMP_SPEC
        from forecast_data.sources.nz_emi import NZ_EMI_REGION_COVERAGE_GUARD, NZ_EMI_SPEC

        self.assertTrue(HEATPUMP_SPEC.default_normalize_by_active_entities)
        self.assertFalse(NZ_EMI_SPEC.default_normalize_by_active_entities)
        self.assertIn(NZ_EMI_REGION_COVERAGE_GUARD, NZ_EMI_SPEC.hygiene.guards_for_level("region"))
        self.assertEqual(NZ_EMI_REGION_COVERAGE_GUARD.min_reference_entities, 2)

    def test_load_bounds_cleaner_entity_scoping(self) -> None:
        demand = LoadBoundsCleaner(min_load_kw=0.0, max_load_kw=100.0, rule_name="d", entity_id="DEMAND")
        self.assertTrue(demand.is_valid_load(-10.0, entity_id="ESR"))
        self.assertFalse(demand.is_valid_load(-10.0, entity_id="DEMAND"))
        self.assertEqual(
            demand.sql_violation_predicate(),
            SqlPredicate("NOT is_missing AND entity_id = ? AND (load_kw < ? OR load_kw > ?)", ("DEMAND", 0.0, 100.0)),
        )
        for bad in ("", " ", " DEMAND"):
            with self.assertRaises(ValueError):
                LoadBoundsCleaner(min_load_kw=0.0, entity_id=bad)

    def test_entity_scoped_hygiene_execution(self) -> None:
        import pathlib
        import tempfile
        from forecast_data.state import StateDb
        from forecast_data.storage.duckdb_store import DuckDbParquetStore

        demand = LoadBoundsCleaner(min_load_kw=0.0, max_load_kw=100.0, rule_name="d", entity_id="DEMAND")
        esr = LoadBoundsCleaner(min_load_kw=-50.0, max_load_kw=50.0, rule_name="e", entity_id="ESR")
        with tempfile.TemporaryDirectory() as tmp:
            store = DuckDbParquetStore(pathlib.Path(tmp))
            store.write_observations([
                Observation(T0, "demo", "DEMAND", -1.0, False, Quality.RECONCILED),
                Observation(T0, "demo", "ESR", -10.0, False, Quality.RECONCILED),
            ])
            with StateDb(store.state_db_path) as db:
                db.upsert_observations([
                    Observation(T0 + 300, "demo", "DEMAND", 120.0, False, Quality.LIVE),
                    Observation(T0 + 300, "demo", "ESR", -60.0, False, Quality.LIVE),
                ])
            report = store.run_hygiene("demo", (demand, esr), dry_run=False)
            self.assertEqual((report.parquet_rows_flagged, report.sqlite_rows_flagged), (1, 2))
            self.assertEqual([(r.rule_name, r.flagged_rows) for r in report.by_rule], [("d", 2), ("e", 1)])


if __name__ == "__main__":
    unittest.main()
