"""Boundary tests for `backtesting.specs` value types and JSON/YAML loaders."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from backtesting.specs import (
    CalendarFilter,
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    StressConfig,
    WalkForwardPolicy,
    load_experiment_spec,
)
from forecasting import SeriesRef

T0 = 1_735_689_600  # 2025-01-01T00:00:00Z (aligned 5m)
DAY = 86_400


def _sample_spec(
    *,
    mode: RunMode = RunMode.VERIFY,
    models: tuple[ModelCandidateSpec, ...] | None = None,
    monte_carlo: MonteCarloSpec | None = None,
) -> ExperimentSpec:
    default_models = (
        ModelCandidateSpec(
            "persist_1h", "persistence", ModelKind.DIRECT, params=(("max_staleness_seconds", 3600), ("lags", (1, 12)))
        ),
        ModelCandidateSpec("saved_v1", "persistence", ModelKind.ARTIFACT, artifact_id="persist-2025-01"),
    )
    return ExperimentSpec(
        name="winter-peak-eval",
        mode=mode,
        models=models if models is not None else default_models,
        series=(SeriesRef("nz_emi", "network", "VECTOR"), SeriesRef("heatpump", "fleet_total")),
        subset=HistorySubset(
            start_utc=T0,
            end_utc=T0 + 14 * DAY,
            calendar_filter=CalendarFilter(months=(1, 2), weekdays=(0, 1, 2, 3, 4), pacific_hours=(17, 18), top_peak_days=5),
            reconciled_only=True,
        ),
        walk_forward=WalkForwardPolicy(
            window_type="expanding",
            initial_train_seconds=7 * DAY,
            refit_cadence_seconds=DAY,
            origin_stride_seconds=900,
            embargo_seconds=7200,
        ),
        horizons_seconds=(3600, 7200),
        target_quantiles=(0.5, 0.999),
        monte_carlo=monte_carlo,
        include_persistence_baseline=True,
        save_artifact_prefix="exp-winter",
    )


class SpecsValidationTest(unittest.TestCase):
    def test_model_candidate_validation_and_artifact_rules(self) -> None:
        cand = ModelCandidateSpec(
            "m-1", "persistence", ModelKind.DIRECT, params=(("lags", (1, 12)), ("alpha", 0.5), ("flag", True))
        )
        self.assertEqual(cand.params_dict, {"lags": [1, 12], "alpha": 0.5, "flag": True})
        art = ModelCandidateSpec("a-1", "persistence", ModelKind.ARTIFACT, artifact_id="art_01")
        self.assertEqual(art.artifact_id, "art_01")

        for bad in (
            dict(alias="../escape", name="persistence", kind=ModelKind.DIRECT),
            dict(alias="", name="persistence", kind=ModelKind.DIRECT),
            dict(alias="ok", name="BadName", kind=ModelKind.DIRECT),
            dict(alias="ok", name="persistence", kind="direct"),
            dict(alias="ok", name="persistence", kind=ModelKind.ARTIFACT, artifact_id=None),
            dict(alias="ok", name="persistence", kind=ModelKind.ARTIFACT, artifact_id="../bad"),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, artifact_id="unexpected"),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("x", float("nan")),)),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("x", float("inf")),)),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("x", [1, 2]),)),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("k", 1), ("k", 2))),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params="not-a-tuple"),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("only_one",),)),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("bad_obj", object()),)),
            dict(alias="ok", name="persistence", kind=ModelKind.DIRECT, params=(("t", (1, float("nan"))),)),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ModelCandidateSpec(**bad)
        none_param = ModelCandidateSpec("m-2", "persistence", ModelKind.DIRECT, params=(("note", "ok"), ("opt", None)))
        self.assertEqual(none_param.params_dict, {"note": "ok", "opt": None})

    def test_calendar_filter_and_history_subset_validation(self) -> None:
        self.assertTrue(CalendarFilter().is_empty)
        self.assertFalse(CalendarFilter(months=(1,)).is_empty)
        for bad_cf in (
            dict(months=(0,)),
            dict(months=[1]),
            dict(months=(13,)),
            dict(months=(True,)),
            dict(months=(1, 1)),
            dict(weekdays=(-1,)),
            dict(weekdays=(7,)),
            dict(weekdays=(False,)),
            dict(pacific_hours=(24,)),
            dict(pacific_hours=(True,)),
            dict(top_peak_days=0),
            dict(top_peak_days=-3),
            dict(top_peak_days=True),
        ):
            with self.subTest(bad_cf=bad_cf):
                with self.assertRaises(ValueError):
                    CalendarFilter(**bad_cf)

        sub = HistorySubset(T0, T0 + 3600)
        self.assertEqual(sub.duration_seconds, 3600)
        for bad_sub in (
            dict(start_utc=T0 + 1, end_utc=T0 + 3600),
            dict(start_utc=T0, end_utc=T0 + 301),
            dict(start_utc=T0, end_utc=T0),
            dict(start_utc=T0 + 300, end_utc=T0),
            dict(start_utc=True, end_utc=T0 + 3600),
            dict(start_utc=T0, end_utc=T0 + 3600, reconciled_only=1),
            dict(start_utc=T0, end_utc=T0 + 3600, calendar_filter="bad"),
        ):
            with self.subTest(bad_sub=bad_sub):
                with self.assertRaises(ValueError):
                    HistorySubset(**bad_sub)

    def test_walk_forward_policy_alignment_and_effective_embargo(self) -> None:
        wf_default = WalkForwardPolicy("expanding", initial_train_seconds=3600)
        self.assertEqual(wf_default.effective_embargo_seconds(3600), 3600)
        self.assertEqual(wf_default.effective_embargo_seconds(7200), 7200)

        wf_explicit = WalkForwardPolicy("sliding", initial_train_seconds=7200, embargo_seconds=3600)
        self.assertEqual(wf_explicit.effective_embargo_seconds(1800), 3600)
        self.assertEqual(wf_explicit.effective_embargo_seconds(3600), 3600)
        with self.assertRaises(ValueError):
            wf_explicit.effective_embargo_seconds(7200)
        with self.assertRaises(ValueError):
            wf_explicit.effective_embargo_seconds(0)

        for bad_wf in (
            dict(window_type="rolling", initial_train_seconds=3600),
            dict(window_type="expanding", initial_train_seconds=0),
            dict(window_type="expanding", initial_train_seconds=350),
            dict(window_type="expanding", initial_train_seconds=True),
            dict(window_type="expanding", initial_train_seconds=3600, refit_cadence_seconds=0),
            dict(window_type="expanding", initial_train_seconds=3600, origin_stride_seconds=150),
            dict(window_type="expanding", initial_train_seconds=3600, embargo_seconds=0),
        ):
            with self.subTest(bad_wf=bad_wf):
                with self.assertRaises(ValueError):
                    WalkForwardPolicy(**bad_wf)  # type: ignore[arg-type]



if __name__ == "__main__":
    unittest.main()
