from __future__ import annotations

import math
import unittest
from datetime import date, datetime, timedelta, timezone

from forecast_data.models import (
    INTERVAL_SECONDS,
    SCHEMA_VERSION,
    CatalogBatch,
    Covariate,
    CovariateSpec,
    Entity,
    HierarchyEntry,
    HierarchyLevel,
    Observation,
    Quality,
    RollupAgg,
    SchemaVersionError,
    SourceBatch,
    SourceSpec,
    align_5m_ceil,
    align_5m_floor,
    mw_to_kw,
    require_utc,
    to_epoch_utc,
    utc_grid_5m,
    validate_5m_timestamp,
    validate_identifier,
    validate_source_id,
    w_to_kw,
)


class TimeAndSlugHelpersTest(unittest.TestCase):
    def test_require_utc_and_epoch_helpers(self) -> None:
        nzdt = timezone(timedelta(hours=13))
        dt = datetime(2026, 12, 5, 13, 5, 0, tzinfo=nzdt)
        self.assertEqual(require_utc(dt), datetime(2026, 12, 5, 0, 5, 0, tzinfo=timezone.utc))
        self.assertEqual(to_epoch_utc(datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)), 1767225900)
        with self.assertRaises(ValueError):
            require_utc(datetime(2026, 12, 5, 0, 5, 0))
        with self.assertRaises(ValueError):
            to_epoch_utc(datetime(2026, 1, 1, 0, 5, 0))

    def test_align_validate_and_utc_grid(self) -> None:
        self.assertEqual((INTERVAL_SECONDS, SCHEMA_VERSION), (300, 2))
        self.assertEqual((align_5m_floor(899), align_5m_ceil(601)), (600, 900))
        dt = datetime(1970, 1, 1, 0, 10, 1, tzinfo=timezone.utc)
        self.assertEqual((align_5m_floor(dt), align_5m_ceil(dt)), (600, 900))
        for fn in (align_5m_floor, align_5m_ceil, validate_5m_timestamp):
            for bad in (True, False, -1, 1.5, "300"):
                with self.subTest(fn=fn.__name__, bad=bad), self.assertRaises(ValueError):
                    fn(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_5m_timestamp(301)
        self.assertEqual((utc_grid_5m(600, 600), utc_grid_5m(600, 1500)), ((), (600, 900, 1200)))
        self.assertEqual(
            (len(utc_grid_5m(0, 86400)), len(utc_grid_5m(0, 23 * 3600)), len(utc_grid_5m(0, 25 * 3600))),
            (288, 276, 300),
        )
        for start, end in ((1, 600), (0, 599), (900, 600)):
            with self.assertRaises(ValueError):
                utc_grid_5m(start, end)

    def test_slug_validation_and_unit_conversions(self) -> None:
        self.assertEqual(validate_source_id("nz_emi"), "nz_emi")
        self.assertEqual(validate_identifier("caiso_v2", "name"), "caiso_v2")
        for bad in ("", "NZ_EMI", "9bad", "has-dash", "has space", "a" * 65, 123, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_source_id(bad)
        self.assertAlmostEqual(mw_to_kw(-3.8), -3800.0)
        self.assertAlmostEqual(w_to_kw(2500), 2.5)
        for fn in (mw_to_kw, w_to_kw):
            for bad_val in (True, False, math.nan, math.inf, -math.inf, "1.0"):
                with self.assertRaises(ValueError):
                    fn(bad_val)  # type: ignore[arg-type]
        self.assertTrue(issubclass(SchemaVersionError, RuntimeError))


class RecordsAndSpecsTest(unittest.TestCase):
    TS = 1767225900

    def test_observation_and_covariate_validation(self) -> None:
        obs = Observation(self.TS, "nz_emi", "ARI1102", -3800.0, False, Quality.RECONCILED)
        self.assertFalse(hasattr(obs, "__dict__"))
        self.assertEqual((obs.year_month, obs.timestamp_dt), ((2026, 1), datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)))
        missing = Observation(self.TS, "heatpump", "42", None, True, Quality.LIVE)
        self.assertTrue(missing.is_missing and missing.load_kw is None)
        for args in [
            (self.TS + 1, "nz_emi", "ARI1102", 1.0, False, Quality.LIVE),
            (self.TS, "BAD", "ARI1102", 1.0, False, Quality.LIVE),
            (self.TS, "nz_emi", "  ", 1.0, False, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", None, False, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", 1.0, True, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", math.nan, False, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", 1.0, False, "live"),
        ]:
            with self.assertRaises(ValueError):
                Observation(*args)  # type: ignore[arg-type]

        cov = Covariate(self.TS, "nz_emi", "ARI1102", "generation_kw", 500.0, Quality.RECONCILED)
        self.assertFalse(hasattr(cov, "__dict__"))
        self.assertEqual((cov.year_month, cov.timestamp_dt.year), ((2026, 1), 2026))
        for cov_args in [
            (self.TS + 5, "nz_emi", "ARI1102", "generation_kw", 1.0, Quality.LIVE),
            (self.TS, "BAD", "ARI1102", "generation_kw", 1.0, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", "BadName", 1.0, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", "generation_kw", math.nan, Quality.LIVE),
            (self.TS, "nz_emi", "ARI1102", "generation_kw", True, Quality.LIVE),
        ]:
            with self.assertRaises(ValueError):
                Covariate(*cov_args)

    def test_entity_and_hierarchy_entry_validation(self) -> None:
        ent = Entity("heatpump", "42", "Bristol 5kW", (("hp_output", "5"),), first_seen_utc=600, last_seen_utc=900)
        self.assertEqual(ent.metadata_dict, {"hp_output": "5"})
        with self.assertRaises(ValueError):
            Entity("heatpump", "42", "Bad", first_seen_utc=900, last_seen_utc=600)
        with self.assertRaises(ValueError):
            Entity("BAD", "42", "Bad")

        entry = HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 1, 1), date(2025, 12, 31))
        self.assertTrue(entry.is_active_on(date(2020, 1, 1)))
        self.assertFalse(entry.is_active_on(date(2026, 1, 1)))
        open_entry = HierarchyEntry("nz_emi", "EMB01", "region", "Auckland", date(2021, 5, 1), include_in_parent_rollup=False)
        self.assertTrue(open_entry.is_active_on(date(2030, 1, 1)))
        for kwargs in [
            dict(source="nz_emi", entity_id="A", level="entity", group_key="X", start_date=date(2020, 1, 1)),
            dict(source="nz_emi", entity_id="A", level="region", group_key="X", start_date=date(2025, 1, 2), end_date=date(2025, 1, 1)),
            dict(source="nz_emi", entity_id="A", level="region", group_key="X", start_date=datetime(2025, 1, 1)),
            dict(source="nz_emi", entity_id="A", level="region", group_key="X", start_date=date(2025, 1, 1), include_in_parent_rollup=1),
        ]:
            with self.assertRaises(ValueError):
                HierarchyEntry(**kwargs)  # type: ignore[arg-type]

    def test_source_spec_and_batches_validation(self) -> None:
        spec = SourceSpec(
            source_id="caiso",
            display_name="CAISO 5m",
            timezone="America/Los_Angeles",
            earliest_date=date(2024, 1, 1),
            covariates=(
                CovariateSpec("solar_kw", "Solar (kW)", RollupAgg.SUM, plot_enabled=True),
                CovariateSpec("is_curtailed", "Curtailed", RollupAgg.AVG, plot_enabled=False),
            ),
            hierarchy_levels=(
                HierarchyLevel("total", "CAISO Total", default_key="CAISO"),
                HierarchyLevel("tac", "TAC Area"),
            ),
            entity_level_label="Sub-LAP",
            supports_live=True,
            default_workers=2,
        )
        self.assertEqual([c.name for c in spec.plot_covariates], ["solar_kw"])
        self.assertEqual(spec.valid_levels, ("total", "tac", "entity"))
        self.assertEqual(spec.default_level, "total")
        self.assertIn("solar_kw", spec.covariate_map)
        self.assertIn("tac", spec.hierarchy_level_map)

        flat_spec = SourceSpec("flat_src", "Flat", "UTC", date(2024, 1, 1), supports_fleet_modes=True)
        self.assertEqual(flat_spec.valid_levels, ("fleet_total", "per_active_mean", "fixed_cohort", "entity"))
        self.assertEqual(flat_spec.default_level, "fleet_total")

        batch = SourceBatch(observations=(), covariates=(), entities=())
        cat = CatalogBatch(entities=(), hierarchy=())
        self.assertEqual((batch.observations, cat.hierarchy), ((), ()))

        with self.assertRaises(ValueError):
            SourceSpec("caiso", "CAISO", "Not/A_Zone", date(2024, 1, 1))
        with self.assertRaises(ValueError):
            SourceSpec("caiso", "CAISO", "UTC", date(2024, 1, 1), default_workers=0)
        with self.assertRaises(ValueError):
            SourceSpec("caiso", "CAISO", "UTC", date(2024, 1, 1), covariates=(
                CovariateSpec("dup", "A", RollupAgg.SUM), CovariateSpec("dup", "B", RollupAgg.AVG),
            ))
        with self.assertRaises(ValueError):
            HierarchyLevel("fleet_total", "Reserved")

    def test_public_facade_exports_expected_symbols(self) -> None:
        import forecast_data

        for name in forecast_data.__all__:
            self.assertTrue(hasattr(forecast_data, name), f"missing export: {name}")
        self.assertIs(forecast_data.INTERVAL_SECONDS, INTERVAL_SECONDS)
        self.assertIs(forecast_data.RollupAgg, RollupAgg)
        self.assertIs(forecast_data.SourceSpec, SourceSpec)
        self.assertIn("ObjectStore", forecast_data.__all__)
        self.assertIn("GcsCliObjectStore", forecast_data.__all__)
        self.assertTrue(issubclass(forecast_data.GcsCliObjectStore, forecast_data.ObjectStore))

    def test_source_spec_last_completed_local_date(self) -> None:
        ny_spec = SourceSpec("nyiso", "NYISO", "America/New_York", date(2001, 5, 26))
        utc_spec = SourceSpec("heatpump", "HP", "UTC", date(2020, 1, 1))
        nz_spec = SourceSpec("nz_emi", "NZ", "Pacific/Auckland", date(2020, 9, 10))
        t_early_utc = datetime(2026, 12, 22, 3, 35, tzinfo=timezone.utc)
        self.assertEqual(ny_spec.last_completed_local_date(t_early_utc), date(2026, 12, 20))
        self.assertEqual(utc_spec.last_completed_local_date(t_early_utc), date(2026, 12, 21))
        self.assertEqual(nz_spec.last_completed_local_date(t_early_utc), date(2026, 12, 21))
        t_nz_next_day = datetime(2026, 12, 21, 15, 0, tzinfo=timezone.utc)
        self.assertEqual(nz_spec.last_completed_local_date(t_nz_next_day), date(2026, 12, 21))
        self.assertEqual(utc_spec.last_completed_local_date(t_nz_next_day), date(2026, 12, 20))
        with self.assertRaises(ValueError):
            ny_spec.last_completed_local_date(datetime(2026, 12, 22, 3, 35))


if __name__ == "__main__":
    unittest.main()
