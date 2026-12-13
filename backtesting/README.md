# `backtesting`

Validated experiment specs, leak-free walk-forward splitting, bounded DuckDB staging, SQLite WAL checkpoints, vectorized metrics, synthetic Monte Carlo generators, execution engine, checkpointed runner, status-page `models` snapshots, and thin CLI for `wlindley/forecast`.

## User / Consumer Guide

### CLI Quickstart (`python3 -m backtesting`)

> **Environment**: `backtesting` requires the dependencies in `requirements.txt`. On a laptop, activate a local virtualenv (`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`); on `agents-vm`, invoke `/opt/forecast-data/venv/bin/python -m backtesting ...`.

1. **Validate a spec and print its canonical SHA-256 digest** (using the starter canonical smoke preset):
   ```bash
   python3 -m backtesting validate-spec backtesting/presets/canonical_smoke.yaml
   ```
2. **Inspect registered direct/trainable forecasters, Monte Carlo generators, and built-in metrics**:
   ```bash
   python3 -m backtesting list
   python3 -m backtesting list --json
   ```
3. **Run the canonical smoke preset** against local Parquet data and emit a `models` status snapshot:
   ```bash
   python3 -m backtesting run \
     --spec backtesting/presets/canonical_smoke.yaml \
     --data-dir /var/lib/forecast-data \
     --out-dir out/smoke \
     --snapshot-out out/smoke/models_snapshot.json
   ```
4. **Run ad-hoc verification, training, or Monte Carlo** (accepting `source/level[/key]` or `source:level[:key]`):
   ```bash
   python3 -m backtesting run \
     --mode verify \
     --models all \
     --series heatpump/fleet_total,nz_emi/total/NZ \
     --start-date 2025-12-01 --end-date 2025-12-08 \
     --initial-train-days 1 --stride-seconds 3600 \
     --horizon-seconds 3600 --target-quantile 0.999 \
     --data-dir /var/lib/forecast-data \
     --out-dir out/adhoc-verify
   ```
   - `--models all` expands to all registered direct models in `verify` / `monte_carlo` mode, or all registered trainable models in `train_and_verify` mode (deduplicating when combined with explicit tokens).
   - **Incremental merge backtesting (`--models changed`)**: compares `default_registry()` against `<artifact-bucket>/candidates.json` (plus optional `--changed-since <git-range>`, e.g. `HEAD~1..HEAD`) and evaluates **only** models that are new, version-bumped, missing from the latest canonical window, or whose source module changed in git. Automatically pins the evaluation window to the latest canonical `[subset_start_utc, subset_end_utc]` in `candidates.json` (when `--start-date`/`--end-date` are omitted) and exits `0` with zero DuckDB/Parquet compute when no models need evaluation.
   - Pass `--merge-leaderboard` alongside `--snapshot-out` and `--previous-snapshot` to upsert rows and traces into an existing `models` snapshot whenever `[subsetStartUtc, subsetEndUtc]` matches, preserving already-evaluated models on the status page.
   - Pass `--summary-md <path>` to append a GitHub-Flavored Markdown comparison table (or incremental skip notice) for `$GITHUB_STEP_SUMMARY` or PR comments.
   - Runtime env defaults (overridable via flags): `--data-dir` (`$FORECAST_DATA_DIR`), `--artifacts-dir` (`$FORECAST_BACKTEST_DIR/artifacts`), `--artifact-bucket` (`$FORECAST_ARTIFACT_BUCKET`), `--lock-path` (`$FORECAST_BACKTEST_DIR/run.lock`).
   - Whenever `--artifact-bucket` / `FORECAST_ARTIFACT_BUCKET` is configured, canonical (`horizon=3600s`, `q=0.999`, both `heatpump/fleet_total` and `nz_emi/total/NZ`, non-Monte-Carlo, unfiltered) runs automatically sync any missing local model artifacts to GCS and upsert candidate scores into `<artifact-bucket>/candidates.json`. Pass `--no-publish-candidates` to opt out.
   - Resume an interrupted run cleanly with `--resume-run-id <run_id>` pointing at the same `--out-dir` (`checkpoints.sqlite` + streaming `predictions.csv`).
   - Pass `--previous-snapshot <path>` alongside `--snapshot-out <path>` so `recentRuns` accumulates across runs.
   - Pass `--json` to any subcommand for machine-readable output.
5. **List saved model artifacts** in a `LocalForecasterStore`:
   ```bash
   python3 -m backtesting list-artifacts --artifacts-dir /var/lib/forecast-backtest/artifacts
   ```

### Python Facade

Import all public classes and functions directly from `backtesting`:

```python
from backtesting import (
    BacktestRunner,
    ExperimentSpec,
    SqliteCheckpointStore,
    StagingConfig,
    build_models_snapshot,
    extract_canonical_candidates,
    load_experiment_spec,
    open_bounded_duckdb_loader,
    publish_candidates,
    write_models_snapshot,
)
```

- `out_dir/run_result.json` is written atomically and round-trips via `BacktestRunResult.from_dict(...)`.
- `out_dir/predictions.csv` streams per-slot predictions fold-by-fold or trial-by-trial without buffering full runs in RAM.
- `RunMode.TRAIN_AND_VERIFY` evaluates each `TRAINABLE` candidate by fitting **one joint `Forecaster` per walk-forward fold across all `spec.series`** (O(1) fitted-model RAM), then fits **one final joint `Forecaster`** across all `spec.series` up to `subset.end_utc - 300s`, persists a single shared artifact to `ForecasterStore` with multi-series `ArtifactProvenance` and provenance tags, attaches that shared `SavedArtifactRecord` to every series slice, and optionally syncs it once to `gs://<bucket>/backtest-artifacts/<artifact_id>` via `ObjectStore.rsync(...)` without touching `active_model`.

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
          /    |    |    \                 |                |
         v     v    v     v                |                |
  incremental splitter staging monte_carlo |                |
         |        \      |      /          |                |
         |         +-----+-----+-----------+----------------+
         |                     v
         |            backtesting.engine (result models, walk-forward, save, Monte Carlo)
         |                     |
         |        +------------+------------+
         |        v                         v
         | backtesting.candidates  backtesting.runner (BacktestRunner, RunLock, checkpoints, CSV/JSON export)
         | (GCS candidate publish)          |
         |        |                         v
         |        |                backtesting.snapshot (SectionSnapshot JSON builder, merge & Markdown summary)
         |        |                         |
         +--------+------------+------------+
                               v
                +--------------+--------------+
                v                             v
         backtesting (__init__.py)     backtesting.cli  <--  backtesting.__main__
            (public facade)            (thin CLI entrypoints in layers.json)
```

### Key Invariants

- **Strict layer discipline**: `backtesting` depends only on public entrypoints (`forecast_common.*`, `forecast_data`, `forecasting`), with `backtesting/cli.py` and `backtesting/__main__.py` registered as thin entrypoints in `quality/contract/layers.json`.
- **Immutability & fail-fast validation**: Every domain spec, fold, metric summary, and result type is `@dataclass(frozen=True)` with strict `to_dict()` / `from_dict()` key validation.
- **Zero lookahead leakage by construction**:
  - `WalkForwardPolicy.effective_embargo_seconds(horizon_seconds)` enforces `embargo >= horizon_seconds`.
  - `TRAINABLE` models receive training context loaded strictly `<= fold.train_as_of_utc` clamped to `[fold.train_start_utc, fold.train_as_of_utc]` bounded by `train_history`.
  - `ARTIFACT` models fail fast if `manifest.trained_as_of_utc > fold.first_eval_origin_utc`.
- **Resumable single-flight execution**: `BacktestRunner` acquires `RunLock` before validating `CheckpointStore` (`spec_sha256` match), skips completed `(model_alias, series_id, horizon_seconds, target_quantile, unit_index)` units on `resume=True`, and never modifies live `active_model` schedules.
