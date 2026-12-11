# `backtesting`

Validated experiment specs, leak-free walk-forward splitting, bounded DuckDB staging, SQLite WAL checkpoints, vectorized metrics, synthetic Monte Carlo generators, execution engine, and checkpointed runner for `wlindley/forecast`.

## User / Consumer Guide

Import specs and fold splitting from `backtesting`, and import engine/runner primitives from their submodules (`backtesting.engine`, `backtesting.runner`, `backtesting.checkpoint`, `backtesting.staging`, `backtesting.metrics`, `backtesting.monte_carlo`):

```python
from backtesting import ExperimentSpec, build_folds, load_experiment_spec
from backtesting.checkpoint import SqliteCheckpointStore
from backtesting.runner import BacktestRunner
```

### Quick Start

1. Load or construct an `ExperimentSpec` (`RunMode.VERIFY`, `RunMode.TRAIN_AND_VERIFY`, or `RunMode.MONTE_CARLO`).
2. Instantiate `BacktestRunner(context_loader, forecaster_store=..., checkpoint_store=..., object_store=..., artifact_bucket_uri=...)`.
3. Execute with optional single-flight lock, checkpoint resume, and atomic output export:
   ```python
   result = runner.run(spec, run_id="bt-001", out_dir="out/bt-001", lock_path="run.lock", resume=False)
   ```
   - `out_dir/run_result.json` is written atomically and round-trips via `BacktestRunResult.from_dict(...)`.
   - `out_dir/predictions.csv` streams per-slot predictions fold-by-fold or trial-by-trial without buffering full runs in RAM.
   - `RunMode.TRAIN_AND_VERIFY` fits a final `Forecaster` up to `subset.end_utc - 300s`, saves it to `ForecasterStore` with provenance tags, and optionally syncs it to `gs://<bucket>/backtest-artifacts/<artifact_id>` via `ObjectStore.rsync(...)` without touching `active_model`.

Run the package test suite (including `mypy` static type checks):

```bash
python3 tools/run_tests.py backtesting/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG

```
forecast_common   forecast_data   forecasting
        \               |              /
         +--------------+-------------+
                        v
        backtesting.specs   backtesting.checkpoint   backtesting.metrics
          /      |      \                  |                |
         v       v       v                 |                |
    splitter  staging  monte_carlo         |                |
          \      |      /                  |                |
           +-----+-----+-------------------+----------------+
                       v
              backtesting.engine (result models, walk-forward, save, Monte Carlo)
                       |
                       v
              backtesting.runner (BacktestRunner, RunLock, checkpoints, CSV/JSON export)
```

### Key Invariants

- **Strict layer discipline**: `backtesting` depends only on public entrypoints (`forecast_common.*`, `forecast_data`, `forecasting`) as enforced by `quality/contract/layers.json`.
- **Immutability & fail-fast validation**: Every domain spec, fold, metric summary, and result type is `@dataclass(frozen=True)` with strict `to_dict()` / `from_dict()` key validation.
- **Zero lookahead leakage by construction**:
  - `WalkForwardPolicy.effective_embargo_seconds(horizon_seconds)` enforces `embargo >= horizon_seconds`.
  - `TRAINABLE` models receive training context loaded strictly `<= fold.train_as_of_utc` clamped to `[fold.train_start_utc, fold.train_as_of_utc]` bounded by `train_history`.
  - `ARTIFACT` models fail fast if `manifest.trained_as_of_utc > fold.first_eval_origin_utc`.
- **Resumable single-flight execution**: `BacktestRunner` acquires `RunLock` before validating `CheckpointStore` (`spec_sha256` match), skips completed `(model_alias, series_id, horizon_seconds, target_quantile, unit_index)` units on `resume=True`, and never modifies live `active_model` schedules.
