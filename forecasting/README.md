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

1. Load a point-in-time `ForecastContext` via `DuckDbContextLoader(store)` (backed by `forecast_data`) or `InMemoryContextLoader(records)` (for unit tests and sliding backtests).
2. Instantiate a model from `default_registry().create("persistence", {"max_staleness_seconds": 3600})` (or a trainable blueprint via `create_trainable(...)`).
3. Call `forecaster.predict(context, ForecastRequest(origin_utc=..., horizon_seconds=3600, target_quantile=0.999))`.
4. Persist and reload models with `LocalForecasterStore(root_dir, registry)` or `InMemoryForecasterStore(registry)` using versioned SHA-256 verified manifests (never `pickle`).

Run the package test suite (including its `mypy` gate):

```bash
python3 tools/run_tests.py forecasting/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG

```
forecast_common.{validation,files}   forecast_data.models
                \                       /
                 v                     v
             forecasting.models (leaf value types & validators)
                      |
                      v
             forecasting.base (ABCs: Forecaster, TrainableForecaster, ContextLoader, ForecasterStore, ForecasterCodec)
            /         |                \
           v          v                 v
in_memory_loader  artifact_store  baselines/persistence.py   data_adapter.py (+ forecast_data.storage)
                                       |
                                       v
                                  registry.py
```

### Key Invariants

- **Zero lookahead leakage**: `SeriesHistory` and `ForecastContext` reject any observation or covariate with `timestamp_utc > as_of_utc` at construction time.
- **Immutability & strict validation**: All domain value types are `@dataclass(frozen=True)` validated via `forecast_common.validation` and `forecasting.models` helpers (booleans, NaN/Inf, unaligned timestamps, and path-traversal IDs fail fast).
- **Safe serialization**: `ForecasterCodec` implementations use explicit versioned formats verified by `ArtifactManifest.payload_sha256` and `payload_bytes`.
