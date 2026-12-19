from __future__ import annotations

import json
import math
import unittest

from forecasting.boundaries.candidates import (
    CANDIDATE_REGISTRY_FILENAME,
    CANDIDATE_REGISTRY_SCHEMA_VERSION,
    CandidateRecord,
    CandidateRegistry,
    CandidateSeriesScore,
    derive_artifact_bucket_uri,
    geometric_mean,
    validate_gcs_uri,
)

_SHA = "a" * 64
_START = 1_762_000_200
_END = _START + 86_400
_EVAL = _END + 600


def _score(
    series_id: str,
    *,
    evaluated_slots: int = 300,
    total_slots: int = 300,
    normalized_pinball_pct: float | None = 0.25,
    abstention_rate_pct: float | None = 0.0,
) -> CandidateSeriesScore:
    return CandidateSeriesScore(
        series_id=series_id,
        evaluated_slots=evaluated_slots,
        total_slots=total_slots,
        normalized_pinball_pct=normalized_pinball_pct,
        abstention_rate_pct=abstention_rate_pct,
        mean_pinball_kw=1.5,
        coverage_pct=99.9,
        pinball_skill_score=0.12,
    )


def _record(
    *,
    model_name: str = "persistence",
    model_version: str = "1",
    forecaster_id: str | None = None,
    params: tuple[tuple[str, str | int | float | bool], ...] = (),
    artifact_id: str | None = None,
    artifact_gcs_uri: str | None = None,
    run_mode: str = "verify",
    evaluated_at_utc: int = _EVAL,
    scores: tuple[CandidateSeriesScore, ...] | None = None,
) -> CandidateRecord:
    return CandidateRecord(
        forecaster_id=forecaster_id or f"{model_name}@{model_version}",
        model_name=model_name,
        model_version=model_version,
        params=params,
        artifact_id=artifact_id,
        artifact_gcs_uri=artifact_gcs_uri,
        horizon_seconds=3600,
        target_quantile=0.999,
        run_id="run-20261212",
        run_mode=run_mode,
        spec_sha256=_SHA,
        subset_start_utc=_START,
        subset_end_utc=_END,
        evaluated_at_utc=evaluated_at_utc,
        series_scores=scores or (_score("nz_emi/total/NZ", normalized_pinball_pct=0.20), _score("heatpump/fleet_total", normalized_pinball_pct=0.30)),
    )


class GcsUriHelpersTest(unittest.TestCase):
    def test_validate_and_derive_artifact_bucket_uri(self) -> None:
        self.assertEqual(CANDIDATE_REGISTRY_FILENAME, "candidates.json")
        self.assertEqual(validate_gcs_uri("gs://my-bucket///"), "gs://my-bucket")
        self.assertEqual(validate_gcs_uri("gs://my-bucket/prefix/v1/"), "gs://my-bucket/prefix/v1")
        self.assertEqual(derive_artifact_bucket_uri("gs://my-bucket/"), "gs://my-bucket/backtest-artifacts")
        self.assertEqual(
            derive_artifact_bucket_uri("gs://my-bucket/backtest-artifacts/"),
            "gs://my-bucket/backtest-artifacts",
        )
        for bad in (
            "",
            "s3://my-bucket",
            "gs://",
            "gs://Bad_Bucket",
            "gs://ab",
            "gs://my-bucket/a b",
            "gs://my-bucket/../escape",
            "gs://my-bucket/./dot",
            "gs://my-bucket//double",
            "gs://my-bucket/bad$seg",
            123,
        ):
            with self.assertRaises(ValueError):
                validate_gcs_uri(bad)


class CandidateSchemaTest(unittest.TestCase):
    def test_record_normalization_mean_score_and_json_round_trip(self) -> None:
        rec = _record(
            model_name="seasonal_quantile",
            params=(("slot_window", 2), ("half_life_days", 14.0)),
        )
        self.assertEqual(rec.params, (("half_life_days", 14.0), ("slot_window", 2)))
        self.assertEqual(tuple(s.series_id for s in rec.series_scores), ("heatpump/fleet_total", "nz_emi/total/NZ"))
        self.assertAlmostEqual(
            rec.canonical_mean_normalized_pinball_pct(("heatpump/fleet_total", "nz_emi/total/NZ")) or 0.0,
            math.sqrt(0.20 * 0.30),
        )
        self.assertIsNone(rec.canonical_mean_normalized_pinball_pct(("heatpump/fleet_total", "missing/s")))
        self.assertIsNone(rec.canonical_mean_normalized_pinball_pct(()))

        rec_zero = _record(
            scores=(
                _score("heatpump/fleet_total", normalized_pinball_pct=0.20),
                _score("nz_emi/total/NZ", normalized_pinball_pct=0.0),
            ),
        )
        self.assertEqual(
            rec_zero.canonical_mean_normalized_pinball_pct(("heatpump/fleet_total", "nz_emi/total/NZ")),
            0.0,
        )
        self.assertAlmostEqual(geometric_mean((0.20, 0.01)), math.sqrt(0.20 * 0.01))
        self.assertEqual(geometric_mean((0.0, 0.5)), 0.0)
        for bad_values in ((), (-0.1, 0.5), (0.0, -0.1), (0.1, float("nan")), (0.0, float("inf"))):
            with self.assertRaises(ValueError):
                geometric_mean(bad_values)

        reg = CandidateRegistry(updated_at_utc=_EVAL, candidates=(rec,))
        parsed = CandidateRegistry.from_json(reg.to_json())
        self.assertEqual(parsed, reg)

    def test_rejects_invalid_scores_records_and_dicts(self) -> None:
        with self.assertRaises(ValueError):
            _score("heatpump/fleet_total", evaluated_slots=10, total_slots=5)
        with self.assertRaises(ValueError):
            _score("heatpump/fleet_total", normalized_pinball_pct=float("nan"))
        with self.assertRaises(ValueError):
            _score("heatpump/fleet_total", abstention_rate_pct=101.0)
        with self.assertRaises(ValueError):
            _score("heatpump/fleet_total", normalized_pinball_pct=-0.1)
        with self.assertRaises(ValueError):
            _record(run_mode="monte_carlo")
        with self.assertRaises(ValueError):
            _record(artifact_id=None, artifact_gcs_uri="gs://my-bucket/art-1")
        with self.assertRaises(ValueError):
            CandidateRecord(
                forecaster_id="persistence@1", model_name="persistence", model_version="1",
                params=(), artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600,
                target_quantile=0.999, run_id="r1", run_mode="verify", spec_sha256=_SHA,
                subset_start_utc=_END, subset_end_utc=_START, evaluated_at_utc=_EVAL,
                series_scores=(_score("heatpump/fleet_total"),),
            )
        with self.assertRaises(ValueError):
            _record(scores=(_score("heatpump/fleet_total"), _score("heatpump/fleet_total")))
        with self.assertRaises(ValueError):
            CandidateRegistry(candidates=(_record(), _record()))
        with self.assertRaises(ValueError):
            CandidateRecord.from_dict({**_record().to_dict(), "unexpected": 1})
        with self.assertRaises(ValueError):
            CandidateRecord.from_dict({**_record().to_dict(), "params": []})
        with self.assertRaises(ValueError):
            CandidateRecord.from_dict({**_record().to_dict(), "series_scores": {}})
        with self.assertRaises(ValueError):
            CandidateSeriesScore.from_dict({**_score("heatpump/fleet_total").to_dict(), "extra": True})
        with self.assertRaises(ValueError):
            CandidateRegistry.from_dict({"schema_version": 2, "updated_at_utc": 0, "candidates": []})
        with self.assertRaises(ValueError):
            CandidateRegistry.from_dict({"schema_version": CANDIDATE_REGISTRY_SCHEMA_VERSION, "updated_at_utc": 0, "candidates": "bad"})
        with self.assertRaises(ValueError):
            CandidateRegistry.from_dict({"schema_version": CANDIDATE_REGISTRY_SCHEMA_VERSION, "updated_at_utc": 0, "candidates": [], "bogus": 1})
        with self.assertRaises(ValueError):
            CandidateRegistry.from_json("{not-json")

    def test_upsert_monotonic_identity_and_deterministic_ordering(self) -> None:
        r_old = _record(model_name="persistence", evaluated_at_utc=_EVAL)
        r_newer = _record(
            model_name="persistence",
            evaluated_at_utc=_EVAL + 3600,
            scores=(_score("heatpump/fleet_total", normalized_pinball_pct=0.10), _score("nz_emi/total/NZ", normalized_pinball_pct=0.10)),
        )
        r_older = _record(
            model_name="persistence",
            evaluated_at_utc=_EVAL - 600,
            scores=(_score("heatpump/fleet_total", normalized_pinball_pct=0.99), _score("nz_emi/total/NZ", normalized_pinball_pct=0.99)),
        )
        r_param = _record(model_name="persistence", params=(("max_staleness_seconds", 1800),), evaluated_at_utc=_EVAL)
        r_art = _record(
            model_name="seasonal_quantile",
            artifact_id="sq-art-1",
            artifact_gcs_uri="gs://my-bucket/backtest-artifacts/sq-art-1/",
            evaluated_at_utc=_EVAL,
        )

        reg = CandidateRegistry().upsert([r_art, r_old, r_param], updated_at_utc=_EVAL)
        self.assertEqual(len(reg.candidates), 3)
        reg2 = reg.upsert([r_newer, r_older], updated_at_utc=_EVAL + 3600)
        self.assertEqual(len(reg2.candidates), 3)
        by_key = {c.identity_key: c for c in reg2.candidates}
        self.assertEqual(by_key[r_old.identity_key].evaluated_at_utc, _EVAL + 3600)
        self.assertAlmostEqual(by_key[r_old.identity_key].scores_by_series["heatpump/fleet_total"].normalized_pinball_pct or 0.0, 0.10)
        self.assertEqual(by_key[r_art.identity_key].artifact_gcs_uri, "gs://my-bucket/backtest-artifacts/sq-art-1")
        raw = reg2.to_json()
        self.assertEqual(json.loads(raw)["schema_version"], 1)
        self.assertEqual(CandidateRegistry.from_json(raw), reg2)

        r_1w = CandidateRecord(
            forecaster_id="persistence@1", model_name="persistence", model_version="1", params=(),
            artifact_id=None, artifact_gcs_uri=None, horizon_seconds=604800, target_quantile=0.999,
            run_id="run-1w", run_mode="verify", spec_sha256=_SHA, subset_start_utc=_START,
            subset_end_utc=_END, evaluated_at_utc=_EVAL, series_scores=r_old.series_scores,
        )
        r_q95 = CandidateRecord(
            forecaster_id="persistence@1", model_name="persistence", model_version="1", params=(),
            artifact_id=None, artifact_gcs_uri=None, horizon_seconds=3600, target_quantile=0.95,
            run_id="run-q95", run_mode="verify", spec_sha256=_SHA, subset_start_utc=_START,
            subset_end_utc=_END, evaluated_at_utc=_EVAL, series_scores=r_old.series_scores,
        )
        reg3 = reg2.upsert([r_1w, r_q95], updated_at_utc=_EVAL + 7200)
        self.assertEqual(len(reg3.candidates), 5)
        self.assertNotEqual(r_old.identity_key, r_1w.identity_key)
        self.assertNotEqual(r_old.identity_key, r_q95.identity_key)
        self.assertEqual(r_old.forecaster_identity_key, r_1w.forecaster_identity_key)


if __name__ == "__main__":
    unittest.main()
