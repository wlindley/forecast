# `backtesting`

Validated experiment, subset, walk-forward, and Monte Carlo specifications plus leak-free fold & origin splitting for `wlindley/forecast`.

## User / Consumer Guide

Import the public API directly from `backtesting`:

```python
from backtesting import (
    BacktestFold,
    CalendarFilter,
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    StressConfig,
    WalkForwardPolicy,
    build_folds,
    load_experiment_spec,
)
```

### Quick Start

1. Load an experiment configuration from `.yaml`, `.yml`, or `.json` via `load_experiment_spec(path)` (or construct `ExperimentSpec` directly).
2. Generate leak-free walk-forward folds with `build_folds(spec.subset, spec.walk_forward, horizon_seconds=3600)`:
   - Expanding windows keep `train_start_utc == subset.start_utc`; sliding windows keep `train_window_seconds == initial_train_seconds`.
   - `CalendarFilter` evaluates `months`, `weekdays`, `pacific_hours`, and `top_peak_days` in `America/Los_Angeles` via `zoneinfo` (handling DST spring-forward and fall-back transitions cleanly).
   - Every returned `BacktestFold` guarantees `train_as_of_utc + embargo_seconds <= first_eval_origin_utc` with `embargo_seconds >= horizon_seconds` and `last_eval_origin_utc + horizon_seconds < subset.end_utc`.

Run the package test suite (including `mypy` static type checks):

```bash
python3 tools/run_tests.py backtesting/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG

```
forecast_common.validation    forecast_data    forecasting
         \                          |              /
          +------------+------------+-------------+
                       v
              backtesting.specs (immutable specs, enums, JSON/YAML loaders)
                       |
                       v
              backtesting.splitter (BacktestFold, build_folds)
                       |
                       v
              backtesting.__init__ (public facade via __all__)
```

### Key Invariants

- **Strict layer discipline**: `backtesting` depends only on public entrypoints (`forecast_common.validation`, `forecast_data`, `forecasting`) as enforced by `quality/contract/layers.json`.
- **Immutability & fail-fast validation**: Every domain type is `@dataclass(frozen=True)`. Booleans masquerading as ints, NaN/Inf floats, unaligned 5-minute timestamps, path-traversal IDs, duplicate keys/aliases, invalid mode combinations, and unknown YAML/JSON keys raise `ValueError` at construction or load time.
- **Zero lookahead leakage by construction**: `WalkForwardPolicy.effective_embargo_seconds(horizon_seconds)` enforces `embargo >= horizon_seconds`, and `BacktestFold` rejects any origin before `eval_start_utc` or at/after `eval_end_utc`.
- **Safe YAML loading**: `load_experiment_spec` exclusively uses `yaml.safe_load` and rejects non-mapping roots.
