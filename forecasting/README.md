# `forecasting`

Model-agnostic point/quantile forecasting contracts, point-in-time data loaders, versioned artifact stores, and baseline models for `wlindley/forecast`.

## User / Consumer Guide

Import the public API directly from `forecasting`:

```python
from forecasting import (
    ArtifactProvenance,
    ForecastRequest,
    LocalForecasterStore,
    SeriesRef,
    default_registry,
)
```

### Quick Start

1. Load a point-in-time `ForecastContext` via `DuckDbContextLoader(store, default_source_specs())` (backed by `forecast_data`) or `InMemoryContextLoader(records)` (for unit tests and sliding backtests).
2. Instantiate a model from `default_registry().create("persistence", {"max_staleness_seconds": 3600})`, `default_registry().create("persistence_residual_quantile")`, `default_registry().create("seasonal_quantile", {"half_life_days": 14.0})`, `default_registry().create("ramp_blended_seasonal", {"phi": 0.85})`, `default_registry().create("diurnal_ratio")`, or `default_registry().create("knn_trajectory_analog", {"k_neighbors": 50})` (or a trainable blueprint via `create_trainable(...)`).
3. Call `forecaster.predict(context, ForecastRequest(origin_utc=..., horizon_seconds=3600, target_quantile=0.999))`.
4. Score realized predictions against actuals with `pinball_loss`, `evaluate_slots`, `summarize_window`, and `compute_trailing_windows` (canonical `tau = 0.999` asymmetric pinball loss, 999:1 shortfall-to-excess ratio, across `CANONICAL_BENCHMARK_TARGETS`).
5. Record Pacific-weekend active-forecaster transitions via `SqliteForecasterScheduleStore` / `InMemoryForecasterScheduleStore` and write-once issued forecasts via `SqliteForecastLogStore` / `InMemoryForecastLogStore`.
6. Run the live forecaster, leak-free 30-day backfill, and `active_model` status snapshot builder via `ActiveForecasterService` / `build_active_model_snapshot` or the CLI:

```bash
python3 -m forecasting status [--data-dir /var/lib/forecast-data] [--json]
python3 -m forecasting switch --model persistence --effective-from 2026-11-07T00:00:00-08:00 --reason "Promote"
python3 -m forecasting promote [--dry-run] [--artifact-bucket gs://<bucket>/backtest-artifacts] [--json]
python3 -m forecasting backfill --days 30 --bootstrap
python3 -m forecasting run --bootstrap-days 30 --lookback-minutes 60
python3 -m forecasting snapshot --days 30 --out /var/lib/forecast-data/snapshots/active_model/latest.json
```

7. Auto-promote the best verified candidate from GCS (`gs://<bucket>/backtest-artifacts/candidates.json`) via `GcsCandidateRegistryStore`, `evaluate_candidates`, `promote_best_forecaster`, or `python3 -m forecasting promote`:
   - Resolves the artifact bucket from `--artifact-bucket`, `$FORECAST_ARTIFACT_BUCKET`, or `$FORECAST_BACKUP_BUCKET` + `/backtest-artifacts`.
   - Enforces canonical series coverage (`heatpump/fleet_total` and `nz_emi/total/NZ`), `>= 288` evaluated slots per series, `<= 5%` abstention rate per series, `<= 30`-day candidate age, local resolvability, `>= 1%` relative improvement hysteresis over the current active forecaster, and Pacific-weekend race-free scheduling (`effective_from_utc` strictly after `now`, latest schedule entry, and latest issued forecast origin).
   - For artifact-backed winners, stages downloads from GCS, verifies SHA-256 and codec deserialization via `LocalForecasterStore`, and swaps atomically before appending to `forecasting.sqlite`.
8. Persist and reload fitted model artifacts with `LocalForecasterStore(root_dir, registry)` or `InMemoryForecasterStore(registry)` using versioned SHA-256 verified manifests (schema v2 stores `series: tuple[SeriesRef, ...]` for single- or multi-series trained forecasters while remaining backward-compatible with v1 single-series manifests; never `pickle`). `TrainableForecaster.fit(training_contexts, ...)` accepts one or more aligned `ForecastContext`s so a single fitted `Forecaster` artifact can serve all canonical series.

Run the package test suite (including its `mypy` gate):

```bash
python3 tools/run_tests.py forecasting/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG

```
forecast_common.{clock,files,validation}  forecast_data (public facade)
                \                           /
                 v                         v
             forecasting.models (leaf value types & validators)
                /         |                 \
               v          v                  v
    forecasting.base   forecasting.canonical  sqlite_schema
      /    |    \             |               /        \
     v     v     v            v              v          v
in_memory artifact baselines/* boundaries.{stores,candidates} (shared WAL DB)
_loader   _store   (persistence, persistence_residual_quantile, seasonal_quantile, ramp_blended_seasonal, diurnal_ratio, knn_trajectory_analog)
                       |       /      |      \       \
                       v      v       v       v       v
                  registry scoring schedule_store forecast_log candidate_store
                       \     /   \     |        /            /
                        v   /     v    v       v            /
                       runner       snapshot               /
                         |  \       /                     /
                         v   \     /                     /
                     promotion \   /                    /
                           \    v v                    /
                            cli.py <------------------+
                              ^
                              |
                         __main__.py
```

### Key Invariants

- **Zero lookahead leakage**: `SeriesHistory` and `ForecastContext` reject any observation or covariate with `timestamp_utc > as_of_utc` at construction time.
- **Immutability & strict validation**: All domain value types are `@dataclass(frozen=True)` validated via `forecast_common.validation` and `forecasting.models` helpers (booleans, NaN/Inf, unaligned timestamps, and path-traversal IDs fail fast).
- **Pacific-weekend active-forecaster rule**: `ActiveForecasterEntry` enforces Saturday/Sunday in `America/Los_Angeles` (`zoneinfo`) and `ForecasterScheduleStore.append()` enforces strict monotonic append-only transitions (`ScheduleRuleError`).
- **Write-once forecast log**: `ForecastLogStore.record_many()` uses `INSERT OR IGNORE` keyed by `(series_id, origin_utc, horizon_seconds, target_quantile)` so issued forecasts are never overwritten.
- **Safe serialization**: `ForecasterCodec` implementations use explicit versioned formats verified by `ArtifactManifest.payload_sha256` and `payload_bytes`.
