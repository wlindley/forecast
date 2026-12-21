from __future__ import annotations

import math
import unittest

from forecast_data.models import INTERVAL_SECONDS
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ComputeTier,
    CovariatePoint,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
    validate_artifact_id,
)

T0 = 1_764_547_200


class HistorySpecTest(unittest.TestCase):
    def test_valid_defaults_and_child_lookback(self) -> None:
        spec = HistorySpec()
        self.assertEqual(spec.lookback_seconds, 3600)
        self.assertEqual(spec.lookback_steps, 12)
        self.assertEqual(spec.effective_children_lookback_seconds, 0)

        with_children = HistorySpec(lookback_seconds=1800, covariates=("outside_temp_c",), include_children=True)
        self.assertEqual(with_children.effective_children_lookback_seconds, 1800)

        capped = HistorySpec(lookback_seconds=3600, include_children=True, children_lookback_seconds=600)
        self.assertEqual(capped.effective_children_lookback_seconds, 600)
        self.assertEqual(HistorySpec(lookback_seconds=0).lookback_steps, 0)
        self.assertEqual(HistorySpec.from_dict(capped.to_dict()), capped)

    def test_rejects_invalid_history_spec_fields(self) -> None:
        bad_cases = [
            dict(lookback_seconds=-300),
            dict(lookback_seconds=150),
            dict(lookback_seconds=True),
            dict(covariates="outside_temp_c"),
            dict(covariates=("BAD",)),
            dict(covariates=("a", "a")),
            dict(include_children=1),
            dict(include_children=False, children_lookback_seconds=300),
            dict(include_children=True, lookback_seconds=600, children_lookback_seconds=900),
            dict(include_children=True, children_lookback_seconds=-300),
            dict(include_children=True, children_lookback_seconds=100),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HistorySpec(**kwargs)  # type: ignore[arg-type]


class SeriesRefAndPointsTest(unittest.TestCase):
    def test_valid_series_refs_and_roundtrip(self) -> None:
        refs = [
            (SeriesRef("nz_emi", "total"), "nz_emi/total"),
            (SeriesRef("nz_emi", "network", "VECTOR"), "nz_emi/network/VECTOR"),
            (SeriesRef("nz_emi", "entity", "OTA2201"), "nz_emi/entity/OTA2201"),
            (SeriesRef("heatpump", "fleet_total"), "heatpump/fleet_total"),
            (SeriesRef("heatpump", "per_active_mean"), "heatpump/per_active_mean"),
            (SeriesRef("heatpump", "fixed_cohort", cohort_before_utc=T0), f"heatpump/fixed_cohort/before:{T0}"),
        ]
        for ref, expected_id in refs:
            self.assertEqual(ref.canonical_id, expected_id)
            self.assertEqual(SeriesRef.from_dict(ref.to_dict()), ref)

    def test_rejects_invalid_series_refs(self) -> None:
        bad_cases = [
            dict(source="BAD", level="total"),
            dict(source="nz_emi", level="BAD"),
            dict(source="nz_emi", level="entity"),
            dict(source="nz_emi", level="entity", key=" "),
            dict(source="nz_emi", level="entity", key=" OTA "),
            dict(source="nz_emi", level="entity", key="OTA", cohort_before_utc=T0),
            dict(source="heatpump", level="fixed_cohort"),
            dict(source="heatpump", level="fixed_cohort", key="x", cohort_before_utc=T0),
            dict(source="heatpump", level="fixed_cohort", cohort_before_utc=T0 + 1),
            dict(source="heatpump", level="fleet_total", key="all"),
            dict(source="heatpump", level="per_active_mean", cohort_before_utc=T0),
            dict(source="nz_emi", level="network", key="V", cohort_before_utc=T0),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SeriesRef(**kwargs)  # type: ignore[arg-type]

    def test_history_and_covariate_point_invariants(self) -> None:
        self.assertEqual(HistoryPoint(T0, -5, 1).load_kw, -5.0)
        self.assertIsNone(HistoryPoint(T0, None, 0).load_kw)
        self.assertEqual(CovariatePoint(T0, 12).value, 12.0)
        for hp_args in [
            (T0 + 1, 1.0, 1), (T0, None, 1), (T0, 1.0, 0),
            (T0, math.nan, 1), (T0, math.inf, 1), (T0, True, 1), (T0, 1.0, True),
        ]:
            with self.assertRaises(ValueError):
                HistoryPoint(*hp_args)
        for cov_args in [(T0 + 1, 1.0), (T0, math.nan), (T0, True)]:
            with self.assertRaises(ValueError):
                CovariatePoint(*cov_args)


class SeriesHistoryAndContextTest(unittest.TestCase):
    def test_series_history_helpers_and_empty_window(self) -> None:
        ref = SeriesRef("nz_emi", "entity", "OTA2201")
        p0, p2 = HistoryPoint(T0, -12.5, 1), HistoryPoint(T0 + 600, None, 0)
        hist = SeriesHistory(
            ref, T0, T0 + 600, (p0, p2), covariates=(("price_nzd", (CovariatePoint(T0, 42.0),)),)
        )
        self.assertEqual(hist.latest_valid, p0)
        self.assertEqual(hist.valid_count, 1)
        self.assertEqual(hist.covariate_names, ("price_nzd",))
        self.assertEqual(hist.covariate("price_nzd"), (CovariatePoint(T0, 42.0),))
        with self.assertRaises(KeyError):
            hist.covariate("missing")
        self.assertEqual(hist.as_dense_grid(), (p0, HistoryPoint(T0 + INTERVAL_SECONDS, None, 0), p2))
        dense_pts = (p0, HistoryPoint(T0 + INTERVAL_SECONDS, 4.0, 1), p2)
        self.assertIs(SeriesHistory(ref, T0, T0 + 600, dense_pts).as_dense_grid(), dense_pts)

        empty = SeriesHistory(ref, T0 + INTERVAL_SECONDS, T0, ())
        self.assertIsNone(empty.latest_valid)
        self.assertEqual(empty.as_dense_grid(), ())

    def test_series_history_rejects_lookahead_and_ordering_violations(self) -> None:
        ref = SeriesRef("nz_emi", "entity", "OTA2201")
        bad_cases = [
            dict(start_utc=T0, as_of_utc=T0, points=(HistoryPoint(T0 + 300, 1.0, 1),)),
            dict(start_utc=T0, as_of_utc=T0 + 300, points=(HistoryPoint(T0 + 300, 1.0, 1), HistoryPoint(T0, 1.0, 1))),
            dict(start_utc=T0 + 300, as_of_utc=T0 + 600, points=(HistoryPoint(T0, 1.0, 1),)),
            dict(start_utc=T0 + 600, as_of_utc=T0, points=()),
            dict(start_utc=T0 + 300, as_of_utc=T0, points=(HistoryPoint(T0, 1.0, 1),)),
            dict(start_utc=T0, as_of_utc=T0, points=(), covariates=(("c", (CovariatePoint(T0 + 300, 1.0),)),)),
            dict(start_utc=T0, as_of_utc=T0, points=(), covariates=(("c", ()), ("c", ()))),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SeriesHistory(series=ref, **kwargs)  # type: ignore[arg-type]

    def test_forecast_context_enforces_timezone_children_and_as_of_bound(self) -> None:
        net, c1 = SeriesRef("nz_emi", "network", "VECTOR"), SeriesRef("nz_emi", "entity", "OTA2201")
        target = SeriesHistory(net, T0, T0, (HistoryPoint(T0, 100.0, 1),))
        child = SeriesHistory(c1, T0, T0, (HistoryPoint(T0, 100.0, 1),))
        ctx = ForecastContext(net, T0, "Pacific/Auckland", target, children=(child,))
        self.assertEqual(ctx.children, (child,))
        bad_cases = [
            dict(series=net, as_of_utc=T0, timezone="Not/A_Zone", target=target),
            dict(series=c1, as_of_utc=T0, timezone="UTC", target=target),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=SeriesHistory(net, T0, T0 + 300, ())),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, children=(SeriesHistory(c1, T0, T0 + 300, ()),)),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, children=(SeriesHistory(SeriesRef("heatpump", "entity", "HP1"), T0, T0, ()),)),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, children=(SeriesHistory(SeriesRef("nz_emi", "region", "A"), T0, T0, ()),)),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, children=(child, child)),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, cohort_size=-1),
            dict(series=net, as_of_utc=T0, timezone="UTC", target=target, normalize_by_active_entities="yes"),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ForecastContext(**kwargs)  # type: ignore[arg-type]

    def test_effective_normalize_by_active_entities_precedence(self) -> None:
        from forecasting.models import effective_normalize_by_active_entities

        hp = SeriesRef("heatpump", "fleet_total")
        hp_mean = SeriesRef("heatpump", "per_active_mean")
        t_hp = SeriesHistory(hp, T0, T0, (HistoryPoint(T0, 10.0, 2),))
        t_mean = SeriesHistory(hp_mean, T0, T0, (HistoryPoint(T0, 5.0, 2),))
        self.assertTrue(effective_normalize_by_active_entities(True, ForecastContext(hp, T0, "UTC", t_hp)))
        self.assertTrue(effective_normalize_by_active_entities(True, ForecastContext(hp, T0, "UTC", t_hp, normalize_by_active_entities=True)))
        self.assertFalse(effective_normalize_by_active_entities(True, ForecastContext(hp, T0, "UTC", t_hp, normalize_by_active_entities=False)))
        self.assertFalse(effective_normalize_by_active_entities(False, ForecastContext(hp, T0, "UTC", t_hp, normalize_by_active_entities=True)))
        self.assertFalse(effective_normalize_by_active_entities(True, ForecastContext(hp_mean, T0, "UTC", t_mean, normalize_by_active_entities=True)))


class RequestForecastAndSpecTest(unittest.TestCase):
    def test_forecast_request_defaults_and_validation(self) -> None:
        req = ForecastRequest(origin_utc=T0)
        self.assertEqual(req.horizon_seconds, 3600)
        self.assertEqual(req.horizon_steps, 12)
        self.assertEqual(req.target_utc, T0 + 3600)
        self.assertEqual(req.target_quantile, 0.999)
        day_req = ForecastRequest(origin_utc=T0, horizon_seconds=86400, target_quantile=0.5)
        self.assertEqual(day_req.target_utc, T0 + 86400)

        for kwargs in [
            dict(origin_utc=T0 + 1),
            dict(origin_utc=T0, horizon_seconds=0),
            dict(origin_utc=T0, horizon_seconds=150),
            dict(origin_utc=T0, target_quantile=0.0),
            dict(origin_utc=T0, target_quantile=1.0),
            dict(origin_utc=T0, target_quantile=math.nan),
            dict(origin_utc=T0, target_quantile=True),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ForecastRequest(**kwargs)  # type: ignore[arg-type]

    def test_forecast_and_spec_validation(self) -> None:
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        fc = Forecast(ref, T0, 3600, 0.999, -42.5, "persistence", "1", (("staleness_seconds", "0"),))
        self.assertEqual(fc.target_utc, T0 + 3600)
        self.assertEqual(fc.metadata_dict, {"staleness_seconds": "0"})
        spec = ForecasterSpec("persistence", "1.0", HistorySpec(3600), "baseline")
        self.assertEqual(spec.name, "persistence")

        bad_overrides: list[dict[str, object]] = [
            {"predicted_kw": math.nan},
            {"predicted_kw": True},
            {"model_name": "BAD"},
            {"model_version": ""},
            {"metadata": (("k", "1"), ("k", "2"))},
        ]
        for kwargs in bad_overrides:
            base: dict[str, object] = dict(
                series=ref, origin_utc=T0, horizon_seconds=3600, target_quantile=0.999,
                predicted_kw=1.0, model_name="persistence", model_version="1", metadata=(),
            )
            base.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Forecast(**base)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            ForecasterSpec("BAD", "1", HistorySpec())
        with self.assertRaises(ValueError):
            ForecasterSpec("ok", "1", "not_a_spec")  # type: ignore[arg-type]
        self.assertIs(ForecasterSpec("ok", "1", HistorySpec()).compute_tier, ComputeTier.FAST)
        self.assertIs(
            ForecasterSpec("ok", "1", HistorySpec(), compute_tier=ComputeTier.HEAVY).compute_tier,
            ComputeTier.HEAVY,
        )
        with self.assertRaises(ValueError):
            ForecasterSpec("ok", "1", HistorySpec(), compute_tier="heavy")  # type: ignore[arg-type]


class ArtifactModelsTest(unittest.TestCase):
    def test_validate_artifact_id_rejects_traversal_and_bad_chars(self) -> None:
        self.assertEqual(validate_artifact_id("model_v1.0-alpha"), "model_v1.0-alpha")
        for bad in ("", "..", "a..b", "../x", "a/b", ".hidden", "-dash", "a" * 129, 123):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_artifact_id(bad)

    def test_provenance_and_manifest_roundtrip_and_validation(self) -> None:
        ref = SeriesRef("nz_emi", "network", "VECTOR")
        ref_hp = SeriesRef("heatpump", "fleet_total")
        prov = ArtifactProvenance(
            artifact_id="vec-2025-12-01",
            series=(ref_hp, ref),
            trained_as_of_utc=T0,
            horizon_seconds=3600,
            target_quantile=0.999,
            created_utc=T0 + 17,
            tags=(("env", "prod"),),
        )
        self.assertEqual(prov.tags_dict, {"env": "prod"})
        self.assertEqual(prov.series_ids, ("heatpump/fleet_total", "nz_emi/network/VECTOR"))
        manifest = ArtifactManifest(
            artifact_id=prov.artifact_id,
            model_name="persistence",
            model_version="1",
            format_version="1",
            series=(ref_hp, ref),
            trained_as_of_utc=T0,
            horizon_seconds=3600,
            target_quantile=0.999,
            history=HistorySpec(3900),
            created_utc=T0 + 17,
            payload_sha256="a" * 64,
            payload_bytes=28,
            tags=(("env", "prod"),),
        )
        self.assertEqual(ArtifactManifest.from_dict(manifest.to_dict()), manifest)
        self.assertEqual(manifest.tags_dict, {"env": "prod"})
        self.assertEqual(manifest.series_ids, ("heatpump/fleet_total", "nz_emi/network/VECTOR"))

        v1_dict = manifest.to_dict()
        v1_dict["manifest_schema_version"] = 1
        v1_dict["series"] = ref.to_dict()
        v1_loaded = ArtifactManifest.from_dict(v1_dict)
        self.assertEqual(v1_loaded.series, (ref,))

        for bad_series in ((), (ref, ref), [ref], ("not-a-ref",)):
            with self.assertRaises(ValueError):
                ArtifactProvenance("ok", bad_series, T0, 3600, 0.999, T0)  # type: ignore[arg-type]
        for bad_sha in ("abc", "A" * 64, "g" * 64):
            with self.assertRaises(ValueError):
                ArtifactManifest(
                    "ok", "persistence", "1", "1", (ref,), T0, 3600, 0.999, HistorySpec(), T0, bad_sha, 10
                )
        bad_dict = manifest.to_dict()
        bad_dict["manifest_schema_version"] = 99
        with self.assertRaises(ValueError):
            ArtifactManifest.from_dict(bad_dict)
        bad_v2 = manifest.to_dict()
        bad_v2["series"] = []
        with self.assertRaises(ValueError):
            ArtifactManifest.from_dict(bad_v2)


if __name__ == "__main__":
    unittest.main()
