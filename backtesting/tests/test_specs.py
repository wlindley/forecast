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

    def test_stress_config_and_monte_carlo_boundary_bounds(self) -> None:
        stress = StressConfig(residual_scale=1.5, upper_tail_boost=1.0, level_shift_kw=-25.0, missingness_rate=0.0, outage_block_steps=0)
        self.assertEqual(stress.level_shift_kw, -25.0)
        self.assertEqual(StressConfig(missingness_rate=0.99, outage_block_steps=12).outage_block_steps, 12)
        for bad_stress in (
            dict(residual_scale=0.0),
            dict(residual_scale=-1.0),
            dict(residual_scale=float("nan")),
            dict(residual_scale=True),
            dict(upper_tail_boost=0.99),
            dict(upper_tail_boost=float("inf")),
            dict(level_shift_kw=float("nan")),
            dict(level_shift_kw=False),
            dict(missingness_rate=-0.01),
            dict(missingness_rate=1.0),
            dict(missingness_rate=float("nan")),
            dict(outage_block_steps=-1),
            dict(outage_block_steps=True),
        ):
            with self.subTest(bad_stress=bad_stress):
                with self.assertRaises(ValueError):
                    StressConfig(**bad_stress)

        mc = MonteCarloSpec(T0, T0 + 7 * DAY, duration_seconds=2 * DAY, trials=1, seed_base=0, stress=stress)
        self.assertEqual(mc.calibration_duration_seconds, 7 * DAY)
        for bad_mc in (
            dict(calibration_start_utc=T0 + 1, calibration_end_utc=T0 + DAY, duration_seconds=DAY),
            dict(calibration_start_utc=T0 + DAY, calibration_end_utc=T0 + DAY, duration_seconds=DAY),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=0),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=305),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, generator="Bad-Gen"),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, trials=0),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, trials=True),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, seed_base=-1),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, seed_base=False),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, train_on_synthetic=1),
            dict(calibration_start_utc=T0, calibration_end_utc=T0 + DAY, duration_seconds=DAY, stress="bad"),
        ):
            with self.subTest(bad_mc=bad_mc):
                with self.assertRaises(ValueError):
                    MonteCarloSpec(**bad_mc)

    def test_experiment_spec_invariants_and_mode_rules(self) -> None:
        base = _sample_spec()
        mc = MonteCarloSpec(T0, T0 + 7 * DAY, duration_seconds=2 * DAY)
        mc_spec = _sample_spec(mode=RunMode.MONTE_CARLO, monte_carlo=mc)
        self.assertEqual(mc_spec.mode, RunMode.MONTE_CARLO)
        trainable = (ModelCandidateSpec("tr_1", "quantile_gbr", ModelKind.TRAINABLE),)
        tv_spec = _sample_spec(mode=RunMode.TRAIN_AND_VERIFY, models=trainable)
        self.assertEqual(tv_spec.mode, RunMode.TRAIN_AND_VERIFY)
        no_prefix = ExperimentSpec(
            name="no-prefix", mode=RunMode.VERIFY, models=base.models, series=base.series,
            subset=base.subset, walk_forward=base.walk_forward, save_artifact_prefix=None,
        )
        self.assertIsNone(no_prefix.save_artifact_prefix)

        base_kwargs = dict(
            name=base.name, mode=base.mode, models=base.models, series=base.series,
            subset=base.subset, walk_forward=base.walk_forward, horizons_seconds=base.horizons_seconds,
            target_quantiles=base.target_quantiles, monte_carlo=None,
            include_persistence_baseline=True, save_artifact_prefix=None,
        )
        invalid_overrides: list[dict[str, object]] = [
            {"name": "../bad"},
            {"mode": "verify"},
            {"models": ()},
            {"models": (base.models[0], base.models[0])},
            {"mode": RunMode.VERIFY, "models": trainable},
            {"series": ()},
            {"series": (base.series[0], base.series[0])},
            {"horizons_seconds": ()},
            {"horizons_seconds": (3600, 3600)},
            {"horizons_seconds": (10_800,)},  # exceeds explicit embargo_seconds=7200
            {"target_quantiles": ()},
            {"target_quantiles": (0.0,)},
            {"target_quantiles": (1.0,)},
            {"target_quantiles": (float("nan"),)},
            {"target_quantiles": (0.5, 0.5)},
            {"mode": RunMode.MONTE_CARLO, "monte_carlo": None},
            {"mode": RunMode.VERIFY, "monte_carlo": mc},
            {"include_persistence_baseline": 1},
            {"save_artifact_prefix": "../escape"},
            {"models": ("not-a-candidate",)},
            {"series": ("not-a-series",)},
            {"subset": "not-a-subset"},
            {"walk_forward": "not-a-wf"},
        ]
        for override in invalid_overrides:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    ExperimentSpec(**{**base_kwargs, **override})  # type: ignore[arg-type]


class SpecsSerializationTest(unittest.TestCase):
    def test_json_and_yaml_round_trip_including_monte_carlo(self) -> None:
        mc = MonteCarloSpec(
            T0, T0 + 7 * DAY, duration_seconds=3 * DAY, trials=10, seed_base=99,
            train_on_synthetic=True, stress=StressConfig(residual_scale=1.2, upper_tail_boost=1.4, level_shift_kw=15.0, missingness_rate=0.05, outage_block_steps=3),
        )
        spec = _sample_spec(mode=RunMode.MONTE_CARLO, monte_carlo=mc)
        payload = spec.to_dict()
        self.assertEqual(ExperimentSpec.from_dict(payload), spec)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "exp.json"
            yaml_path = Path(tmp) / "exp.yaml"
            yml_path = Path(tmp) / "exp.yml"
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            yaml_text = yaml.safe_dump(payload, sort_keys=False)
            yaml_path.write_text(yaml_text, encoding="utf-8")
            yml_path.write_text(yaml_text, encoding="utf-8")

            self.assertEqual(load_experiment_spec(json_path), spec)
            self.assertEqual(load_experiment_spec(yaml_path), spec)
            self.assertEqual(load_experiment_spec(str(yml_path)), spec)

    def test_from_dict_and_loader_reject_unknown_keys_and_malformed_files(self) -> None:
        valid = _sample_spec().to_dict()
        unknown_top = {**valid, "extra_key": 1}
        unknown_model = {**valid, "models": [{**valid["models"][0], "bogus": 2}]}
        unknown_subset = {**valid, "subset": {**valid["subset"], "bogus": True}}
        unknown_cf = {**valid, "subset": {**valid["subset"], "calendar_filter": {"months": [1], "bogus": 3}}}
        unknown_wf = {**valid, "walk_forward": {**valid["walk_forward"], "bogus": 300}}
        unknown_series = {**valid, "series": [{"source": "heatpump", "level": "fleet_total", "bogus": 1}]}
        bad_mode = {**valid, "mode": "unknown_mode"}
        bad_mode_type = {**valid, "mode": 123}
        bad_params = {**valid, "models": [{**valid["models"][0], "params": ["not-a-mapping"]}]}
        bad_seq = {**valid, "horizons_seconds": 3600}
        missing_req = {k: v for k, v in valid.items() if k != "name"}
        for bad_payload in (
            unknown_top, unknown_model, unknown_subset, unknown_cf, unknown_wf,
            unknown_series, bad_mode, bad_mode_type, bad_params, bad_seq, missing_req,
        ):
            with self.subTest(keys=list(bad_payload)):
                with self.assertRaises(ValueError):
                    ExperimentSpec.from_dict(bad_payload)
        with self.assertRaises(ValueError):
            ExperimentSpec.from_dict(["not-a-mapping"])  # type: ignore[arg-type]
        self.assertEqual(
            ExperimentSpec.from_dict({**valid, "mode": RunMode.VERIFY}),
            ExperimentSpec.from_dict(valid),
        )
        no_cf = HistorySubset.from_dict({"start_utc": T0, "end_utc": T0 + 3600})
        self.assertIsNone(no_cf.calendar_filter)
        no_stress = MonteCarloSpec.from_dict(
            {"calibration_start_utc": T0, "calibration_end_utc": T0 + DAY, "duration_seconds": 3600}
        )
        self.assertIsNone(no_stress.stress)

        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "exp.toml"
            bad_ext.write_text("name = 'x'\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_spec(bad_ext)

            bad_yaml = Path(tmp) / "broken.yaml"
            bad_yaml.write_text("name: [unclosed\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_spec(bad_yaml)

            empty_yaml = Path(tmp) / "empty.yaml"
            empty_yaml.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_spec(empty_yaml)

            list_json = Path(tmp) / "list.json"
            list_json.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_spec(list_json)

            with self.assertRaises(FileNotFoundError):
                load_experiment_spec(Path(tmp) / "missing.yaml")


if __name__ == "__main__":
    unittest.main()
