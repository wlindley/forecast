from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_data.models import (
    Covariate,
    CovariateSpec,
    Entity,
    HierarchyEntry,
    HierarchyLevel,
    Observation,
    Quality,
    RollupAgg,
    SourceSpec,
    to_epoch_utc,
)
from forecast_data.sources.registry import default_source_specs
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecasting.base import ContextLoader
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.models import CovariatePoint, HistoryPoint, HistorySpec, SeriesRef

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))


class DuckDbContextLoaderCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = DuckDbParquetStore(pathlib.Path(self._tmp.name))
        self.loader = DuckDbContextLoader(self.store, default_source_specs())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_catalog(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "OTA2201", "network", "VECTOR", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "EMB0111", "network", "VECTOR", date(2020, 1, 1), include_in_parent_rollup=False),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "network", "ORION", date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (), T0, T0 + 600),
                Entity("nz_emi", "ISL0661", "Islington", (), T0, T0 + 600),
                Entity("heatpump", "HP1", "Site 1", (), T0 - 86400, T0 + 600),
                Entity("heatpump", "HP2", "Site 2", (), T0 + 300, T0 + 600),
            ])

    def test_resolve_list_and_validation(self) -> None:
        self._seed_catalog()
        self.assertEqual(self.loader.resolve_series(SeriesRef("nz_emi", "total")), SeriesRef("nz_emi", "total", "NZ"))
        self.assertEqual(
            self.loader.list_series("nz_emi", "network"),
            (SeriesRef("nz_emi", "network", "ORION"), SeriesRef("nz_emi", "network", "VECTOR")),
        )
        self.assertEqual(
            self.loader.list_series("nz_emi", "entity"),
            (SeriesRef("nz_emi", "entity", "ISL0661"), SeriesRef("nz_emi", "entity", "OTA2201")),
        )
        self.assertEqual(
            self.loader.list_series("heatpump", "fixed_cohort", cohort_before_utc=T0),
            (SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0),),
        )
        for bad in (SeriesRef("nz_emi", "network"), SeriesRef("unknown", "total"), SeriesRef("heatpump", "network", "X")):
            with self.assertRaises(ValueError):
                self.loader.resolve_series(bad)

    def test_load_context_target_and_actual_across_hierarchy_and_fleet(self) -> None:
        self._seed_catalog()
        self.store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "EMB0111", 50.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "ISL0661", -20.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "OTA2201", None, True, Quality.LIVE),
            Observation(T0 + 600, "nz_emi", "OTA2201", 999.0, False, Quality.LIVE),
            Observation(T0, "heatpump", "HP1", 2.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "HP2", 4.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "heatpump", "HP1", 3.0, False, Quality.LIVE),
            Observation(T0 + 600, "heatpump", "HP1", 50.0, False, Quality.LIVE),
        ])
        self.assertIsInstance(self.loader, ContextLoader)
        vec = SeriesRef("nz_emi", "network", "VECTOR")
        ctx = self.loader.load_context(vec, as_of_utc=T0 + 300, history_spec=HistorySpec(600))
        self.assertEqual(ctx.timezone, "Pacific/Auckland")
        self.assertEqual(ctx.target.points, (HistoryPoint(T0, 100.0, 1), HistoryPoint(T0 + 300, None, 0)))
        self.assertEqual(self.loader.load_actual(vec, T0 + 600), HistoryPoint(T0 + 600, 999.0, 1))
        self.assertIsNone(self.loader.load_actual(vec, T0 + 900))
        self.assertEqual(
            self.loader.load_context(SeriesRef("nz_emi", "total"), T0, HistorySpec(300)).target.points,
            (HistoryPoint(T0, 80.0, 2),),
        )
        self.assertEqual(
            self.loader.load_context(SeriesRef("heatpump", "per_active_mean"), T0, HistorySpec(300)).target.points,
            (HistoryPoint(T0, 3.0, 2),),
        )
        coh = self.loader.load_context(SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0), T0 + 300, HistorySpec(600))
        self.assertEqual(coh.cohort_size, 1)
        self.assertEqual(coh.target.points, (HistoryPoint(T0, 2.0, 1), HistoryPoint(T0 + 300, 3.0, 1)))

    def test_covariate_rollups_sum_avg_and_zero_leakage(self) -> None:
        self._seed_catalog()
        self.store.write_covariates([
            Covariate(T0, "nz_emi", "OTA2201", "generation_kw", 10.0),
            Covariate(T0, "nz_emi", "ISL0661", "generation_kw", 5.0),
            Covariate(T0, "nz_emi", "EMB0111", "generation_kw", 99.0),
            Covariate(T0, "nz_emi", "OTA2201", "price_nzd_per_mwh", 50.0),
            Covariate(T0, "nz_emi", "ISL0661", "price_nzd_per_mwh", 70.0),
            Covariate(T0 + 300, "nz_emi", "OTA2201", "generation_kw", 999.0),
            Covariate(T0, "heatpump", "HP1", "heat_kw", 6.0),
            Covariate(T0, "heatpump", "HP2", "heat_kw", 10.0),
        ])
        tot = self.loader.load_context(
            SeriesRef("nz_emi", "total"), T0, HistorySpec(300, covariates=("generation_kw", "price_nzd_per_mwh"))
        )
        self.assertEqual(tot.target.covariate("generation_kw"), (CovariatePoint(T0, 15.0),))
        self.assertEqual(tot.target.covariate("price_nzd_per_mwh"), (CovariatePoint(T0, 60.0),))
        hp_mean = self.loader.load_context(
            SeriesRef("heatpump", "per_active_mean"), T0, HistorySpec(300, covariates=("heat_kw",))
        )
        self.assertEqual(hp_mean.target.covariate("heat_kw"), (CovariatePoint(T0, 8.0),))
        with self.assertRaises(ValueError):
            self.loader.load_context(SeriesRef("nz_emi", "total"), T0, HistorySpec(300, covariates=("outside_temp_c",)))

    def test_include_children_capped_lookback_and_third_source_extensibility(self) -> None:
        self._seed_catalog()
        self.store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "OTA2201", 110.0, False, Quality.LIVE),
            Observation(T0 + 600, "nz_emi", "OTA2201", 999.0, False, Quality.LIVE),
            Observation(T0, "nz_emi", "ISL0661", 40.0, False, Quality.RECONCILED),
            Observation(T0 + 300, "nz_emi", "ISL0661", 45.0, False, Quality.LIVE),
            Observation(T0, "nz_emi", "EMB0111", 50.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "HP1", 2.0, False, Quality.RECONCILED),
            Observation(T0, "heatpump", "HP2", 4.0, False, Quality.RECONCILED),
        ])
        self.store.write_covariates([
            Covariate(T0, "nz_emi", "OTA2201", "generation_kw", 10.0),
            Covariate(T0 + 300, "nz_emi", "OTA2201", "generation_kw", 12.0),
            Covariate(T0 + 600, "nz_emi", "OTA2201", "generation_kw", 888.0),
        ])
        spec = HistorySpec(lookback_seconds=600, covariates=("generation_kw",), include_children=True, children_lookback_seconds=300)
        tot = self.loader.load_context(SeriesRef("nz_emi", "total"), T0 + 300, spec)
        self.assertEqual([c.series.key for c in tot.children], ["ISL0661", "OTA2201"])
        self.assertEqual(tot.children[0].points, (HistoryPoint(T0 + 300, 45.0, 1),))
        self.assertEqual(tot.children[1].points, (HistoryPoint(T0 + 300, 110.0, 1),))
        self.assertEqual(tot.children[1].covariate("generation_kw"), (CovariatePoint(T0 + 300, 12.0),))
        leaf = self.loader.load_context(SeriesRef("nz_emi", "entity", "OTA2201"), T0 + 300, spec)
        self.assertEqual(leaf.children, ())
        coh = self.loader.load_context(
            SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0), T0, HistorySpec(300, include_children=True)
        )
        self.assertEqual([c.series.key for c in coh.children], ["HP1"])

        dc_spec = SourceSpec(
            source_id="dc_sim", display_name="DC Sim", timezone="America/Los_Angeles", earliest_date=date(2026, 1, 1),
            covariates=(CovariateSpec("ambient_c", "Ambient C", RollupAgg.AVG),),
            hierarchy_levels=(HierarchyLevel("cluster", "Cluster"),), entity_level_label="Rack",
        )
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("dc_sim", [HierarchyEntry("dc_sim", "RACK1", "cluster", "USW1", date(2026, 1, 1))])
        self.store.write_observations([Observation(T0, "dc_sim", "RACK1", 250.0, False, Quality.RECONCILED)])
        dc_loader = DuckDbContextLoader(self.store, (*default_source_specs(), dc_spec))
        dc_ctx = dc_loader.load_context(SeriesRef("dc_sim", "cluster", "USW1"), T0, HistorySpec(300, include_children=True))
        self.assertEqual(dc_ctx.target.points, (HistoryPoint(T0, 250.0, 1),))
        self.assertEqual([c.series.key for c in dc_ctx.children], ["RACK1"])

    def test_hierarchy_mid_window_reassignment_and_scoped_partition_pruning(self) -> None:
        t_day1 = to_epoch_utc(datetime(2026, 12, 10, 10, 55, tzinfo=timezone.utc))
        t_day2 = to_epoch_utc(datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc))
        t_nov = to_epoch_utc(datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc))
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 1, 1), date(2026, 12, 10)),
                HierarchyEntry("nz_emi", "OTA2201", "region", "AucklandMetro", date(2026, 12, 11)),
            ])
        self.store.write_observations([
            Observation(t_nov, "nz_emi", "OTA2201", 50.0, False, Quality.RECONCILED),
            Observation(t_day1, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(t_day2, "nz_emi", "OTA2201", 200.0, False, Quality.RECONCILED),
        ])
        self.store.partition_path("observations", "nz_emi", 2026, 11).write_bytes(b"corrupt")
        akl = self.loader.load_context(SeriesRef("nz_emi", "region", "Auckland"), t_day2, HistorySpec(600))
        metro = self.loader.load_context(SeriesRef("nz_emi", "region", "AucklandMetro"), t_day2, HistorySpec(600))
        empty = self.loader.load_context(SeriesRef("nz_emi", "region", "MissingRegion"), t_day2, HistorySpec(600))
        self.assertEqual(akl.target.points, (HistoryPoint(t_day1, 100.0, 1),))
        self.assertEqual(metro.target.points, (HistoryPoint(t_day2, 200.0, 1),))
        self.assertEqual(empty.target.points, ())
        self.assertEqual(self.loader.load_actual(SeriesRef("nz_emi", "region", "AucklandMetro"), t_day2), HistoryPoint(t_day2, 200.0, 1))
        self.assertIsNone(self.loader.load_actual(SeriesRef("nz_emi", "region", "Auckland"), t_day2))

    def test_context_loader_reads_from_read_only_wal_store(self) -> None:
        ro_dir = pathlib.Path(self._tmp.name) / "ro_wal_store"
        ro_dir.mkdir()
        writer_store = DuckDbParquetStore(ro_dir)
        writer_store.write_observations([
            Observation(T0, "nz_emi", "OTA2201", 100.0, False, Quality.RECONCILED),
            Observation(T0, "nz_emi", "ISL0661", 40.0, False, Quality.RECONCILED),
        ])
        seed_dir = pathlib.Path(self._tmp.name) / "ro_wal_seed"
        seed_dir.mkdir()
        seed_db = seed_dir / "state.sqlite"
        with StateDb(seed_db) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", "OTA2201", "total", "NZ", date(2020, 1, 1)),
                HierarchyEntry("nz_emi", "ISL0661", "total", "NZ", date(2020, 1, 1)),
            ])
            db.upsert_entities([
                Entity("nz_emi", "OTA2201", "Otahuhu", (), T0, T0 + 300),
                Entity("nz_emi", "ISL0661", "Islington", (), T0, T0 + 300),
            ])
        with StateDb(seed_db) as live_db:
            live_db.upsert_observations([
                Observation(T0 + 300, "nz_emi", "OTA2201", 120.0, False, Quality.LIVE),
                Observation(T0 + 300, "nz_emi", "ISL0661", 50.0, False, Quality.LIVE),
            ])
            shutil.copyfile(seed_db, ro_dir / "state.sqlite")
            shutil.copyfile(seed_dir / "state.sqlite-wal", ro_dir / "state.sqlite-wal")
        try:
            os.chmod(ro_dir / "state.sqlite", 0o444)
            os.chmod(ro_dir / "state.sqlite-wal", 0o444)
            os.chmod(ro_dir, 0o555)
            ro_store = DuckDbParquetStore(ro_dir)
            ro_loader = DuckDbContextLoader(ro_store, default_source_specs())
            try:
                tot = SeriesRef("nz_emi", "total")
                ctx = ro_loader.load_context(tot, as_of_utc=T0, history_spec=HistorySpec(300))
                self.assertEqual(ctx.target.points, (HistoryPoint(T0, 140.0, 2),))
                actual = ro_loader.load_actual(tot, T0 + 300)
                self.assertEqual(actual, HistoryPoint(T0 + 300, 170.0, 2))
            finally:
                ro_store.close()
        finally:
            os.chmod(ro_dir, 0o755)
            for child in ro_dir.iterdir():
                if child.is_file():
                    os.chmod(child, 0o644)

    def test_fleet_total_coverage_guard_causal_parity_and_small_fleet_passthrough(self) -> None:
        t_nov = to_epoch_utc(datetime(2026, 11, 30, 23, 50, tzinfo=timezone.utc))
        t_dec = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        obs = [Observation(t_nov, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED) for i in range(5)]
        obs += [Observation(t_nov + 300, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED) for i in range(2)]
        obs += [Observation(t_nov + 600, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED) for i in range(20)]
        obs += [Observation(t_dec + 300, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED) for i in range(20)]
        obs += [Observation(t_dec + 600, "heatpump", f"S{i}", 1.0, False, Quality.RECONCILED) for i in range(20)]
        obs += [Observation(t_dec + 900, "heatpump", f"S{i}", 2.0, False, Quality.RECONCILED) for i in range(3)]
        obs += [Observation(t_dec + 1200, "heatpump", f"S{i}", 1.5, False, Quality.RECONCILED) for i in range(20)]
        self.store.write_observations(obs)

        ref = SeriesRef("heatpump", "fleet_total")
        ctx_early = self.loader.load_context(ref, as_of_utc=t_nov + 300, history_spec=HistorySpec(600))
        self.assertEqual(ctx_early.target.points, (HistoryPoint(t_nov, 5.0, 5), HistoryPoint(t_nov + 300, 2.0, 2)))

        ctx_cliff = self.loader.load_context(ref, as_of_utc=t_dec + 1200, history_spec=HistorySpec(1200))
        self.assertEqual(ctx_cliff.target.points, (
            HistoryPoint(t_dec + 300, 20.0, 20),
            HistoryPoint(t_dec + 600, 20.0, 20),
            HistoryPoint(t_dec + 900, None, 0),
            HistoryPoint(t_dec + 1200, 30.0, 20),
        ))
        for pt in ctx_cliff.target.points:
            self.assertEqual(self.loader.load_actual(ref, pt.timestamp_utc), pt)
        self.assertEqual(
            self.loader.load_actual(SeriesRef("heatpump", "per_active_mean"), t_dec + 900),
            HistoryPoint(t_dec + 900, 2.0, 3),
        )

    def test_context_normalization_and_nz_region_coverage_guard(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                HierarchyEntry("nz_emi", f"P{i}", "region", "West Coast", date(2020, 1, 1)) for i in range(4)
            ])
        obs = [Observation(T0 + s * 300, "nz_emi", f"P{i}", 10.0, False, Quality.RECONCILED) for s in range(3) for i in range(4)]
        obs.append(Observation(T0 + 900, "nz_emi", "P0", 10.0, False, Quality.RECONCILED))
        obs.append(Observation(T0, "heatpump", "HP1", 2.0, False, Quality.RECONCILED))
        self.store.write_observations(obs)
        hp_ctx = self.loader.load_context(SeriesRef("heatpump", "fleet_total"), T0, HistorySpec(300))
        nz_ctx = self.loader.load_context(SeriesRef("nz_emi", "region", "West Coast"), T0 + 900, HistorySpec(1200))
        self.assertIs(hp_ctx.normalize_by_active_entities, True)
        self.assertIs(nz_ctx.normalize_by_active_entities, False)
        self.assertEqual(nz_ctx.target.points[-1], HistoryPoint(T0 + 900, None, 0))

    def test_load_contexts_batch_matches_load_context_across_sources_and_regions(self) -> None:
        with StateDb(self.store.state_db_path) as db:
            db.replace_entity_hierarchy("nz_emi", [
                *[HierarchyEntry("nz_emi", f"W{i}", "region", "West Coast", date(2020, 1, 1)) for i in range(4)],
                *[HierarchyEntry("nz_emi", f"M{i}", "region", "Marlborough", date(2020, 1, 1)) for i in range(3)],
                *[HierarchyEntry("nz_emi", f"W{i}", "total", "NZ", date(2020, 1, 1)) for i in range(4)],
                *[HierarchyEntry("nz_emi", f"M{i}", "total", "NZ", date(2020, 1, 1)) for i in range(3)],
            ])
        obs = [Observation(T0 + s * 300, "nz_emi", f"W{i}", 10.0 + s, False, Quality.RECONCILED) for s in range(3) for i in range(4)]
        obs += [Observation(T0 + s * 300, "nz_emi", f"M{i}", 20.0 + s, False, Quality.RECONCILED) for s in range(4) for i in range(3)]
        obs.append(Observation(T0 + 900, "nz_emi", "W0", 13.0, False, Quality.RECONCILED))
        obs += [Observation(T0 + s * 300, "heatpump", "HP1", 2.0 + s, False, Quality.RECONCILED) for s in range(4)]
        self.store.write_observations(obs)
        refs = (
            SeriesRef("heatpump", "fleet_total"),
            SeriesRef("nz_emi", "total"),
            SeriesRef("nz_emi", "region", "West Coast"),
            SeriesRef("nz_emi", "region", "Marlborough"),
        )
        batch = self.loader.load_contexts_batch(refs, T0 + 900, HistorySpec(1200))
        for ref in refs:
            expected = self.loader.load_context(ref, T0 + 900, HistorySpec(1200))
            self.assertEqual(batch[expected.series], expected)


if __name__ == "__main__":
    unittest.main()
