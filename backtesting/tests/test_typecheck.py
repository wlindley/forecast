"""Static type-check gate (`mypy`) and public facade checks for `backtesting`."""
from __future__ import annotations

import unittest

import backtesting
from forecast_common.testing import assert_mypy_passes


class BacktestingTypecheckTest(unittest.TestCase):
    def test_mypy_passes_for_backtesting(self) -> None:
        assert_mypy_passes(self, "backtesting")

    def test_public_facade_exports_all_symbols(self) -> None:
        expected = (
            "ExperimentSpec",
            "load_experiment_spec",
            "BacktestFold",
            "build_folds",
            "StagingConfig",
            "open_bounded_duckdb_loader",
            "SqliteCheckpointStore",
            "RunLock",
            "BacktestLockError",
            "MstlBlockBootstrapGenerator",
            "default_generator_registry",
            "BacktestEvaluationSummary",
            "default_metric_registry",
            "BacktestRunResult",
            "run_walk_forward_candidate",
            "BacktestRunner",
            "compute_spec_sha256",
            "CandidatePublishSummary",
            "extract_canonical_candidates",
            "publish_candidates",
            "IncrementalPlan",
            "SelectedModelReason",
            "collect_changed_files",
            "format_incremental_skip_markdown",
            "plan_incremental_run",
            "resolve_model_source_path",
            "resolve_pinned_window",
            "build_models_snapshot",
            "format_run_markdown",
            "write_models_snapshot",
        )
        for symbol in expected:
            self.assertIn(symbol, backtesting.__all__)
        for symbol in backtesting.__all__:
            self.assertTrue(hasattr(backtesting, symbol), symbol)


if __name__ == "__main__":
    unittest.main()
