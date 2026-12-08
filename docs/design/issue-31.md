# Issue #31: Forecast Interface, Point-in-Time Data Adapter & Persistence Baseline

Status: **draft — awaiting owner approval**

## 1. Summary & Confirmed Design Decisions

Define a minimal, extensible forecasting contract in a new top-level `forecasting/` package (strict one-way dependency `forecasting -> forecast_data`) supporting arbitrary electrical load series across any source's hierarchy, variable history lengths without lookahead leakage, configurable forward horizons, and capacity-planning quantiles (default `0.999`). Issue #31 delivers the core interface, point-in-time DuckDB context adapter, model registry, and trivial persistence baseline; objective functions, walk-forward backtesting, real-time scheduling, and additional models will follow in dedicated issues.

| Decision | Confirmed Choice | Rationale |
|---|---|---|
| **Target & output shape** | Single scalar `predicted_kw` at `target_utc = origin_utc + horizon_seconds`, with configurable `horizon_seconds` and `target_quantile` (default `0.999`) | Supports rolling capacity control without ramp-down lag (every 5m slot `t` has its own forecast made at `t - H`, and `horizon = 24h` tracks the diurnal curve instead of staying pinned to the daily peak). |
| **History & anti-leakage** | Declarative `HistorySpec` pushed by the runner as an immutable `ForecastContext` clamped strictly to `timestamp_utc <= as_of_utc` | Keeps forecasters pure (zero DB handles), makes lookahead leakage structurally impossible, simplifies testing, and bounds memory on `e2-medium` (3.8 GiB RAM). `HistoryView` can be added later only if needed. |
| **Hierarchy & extensibility** | Generic `SeriesRef(source, level, key, cohort_before_utc)` validated against `SourceSpec`, with optional child leaf-entity histories via `HistorySpec.include_children` | Works for `nz_emi` (`network`, `entity`, `region`, `island`, `total`), `heatpump` (`fixed_cohort`, `fleet_total`, `per_active_mean`, `entity`), and any future dataset with zero interface changes. |
| **Missingness & abstention** | Raw 5m points (`load_kw: float \| None`, `active_entities: int`, no silent forward-fill in the loader); `predict()` returns `Forecast \| None` | Forecasters see true staleness/dropouts and **may return a non-`None` `Forecast`** despite partial missingness (e.g., 15m poll lag or dropped ticks), returning `None` only when they truly cannot emit a defensible prediction. |
| **Lifecycle** | Stateless `Forecaster` protocol (`spec` + `predict`) + optional `TrainableForecaster(Forecaster)` protocol (`train_history` + `fit(...) -> Forecaster`) | Zero boilerplate for stateless/zero-shot models while giving ML/statistical models an immutable train→predict contract for walk-forward backtesting. |
| **Package layout** | New top-level `forecasting/` package (`forecasting -> forecast_data`, never reverse) | Keeps `forecast_data` focused on ingestion/storage/exploration and isolates modeling cleanly. |

## 2. Architecture & Strict One-Way Module DAG

Core models (like `PersistenceForecaster` and all future forecasters) depend **only** on `forecasting.models` and `forecasting.base` — never on DuckDB, SQLite, or concrete `forecast_data` sources.

```mermaid
flowchart TD
  INIT["forecasting/__init__.py"] --> REG["forecasting/registry.py"]
  INIT --> ADP["forecasting/data_adapter.py"]
  INIT --> BASE["forecasting/base.py"]
  INIT --> MOD["forecasting/models.py"]
  REG --> PERS["forecasting/baselines/persistence.py"]
  REG --> BASE
  REG --> MOD
  PERS --> BASE
  PERS --> MOD
  BASE --> MOD
  ADP --> MOD
  ADP --> FD_STORE["forecast_data/storage/duckdb_store.py"]
  ADP --> FD_MOD["forecast_data/models.py"]
  MOD --> FD_MOD
```

### Point-in-Time Data Flow

```mermaid
flowchart LR
  SPEC["Forecaster.spec.history (HistorySpec)"] --> LOADER["DuckDbContextLoader"]
  STORE[("DuckDbParquetStore (v_observations, v_covariates, v_entities, v_entity_hierarchy)")] --> LOADER
  LOADER -->|"ForecastContext (all ts <= as_of_utc)"| MODEL["Forecaster.predict(context, request)"]
  REQ["ForecastRequest (origin_utc, horizon_seconds, target_quantile)"] --> MODEL
  MODEL --> OUT["Forecast | None"]
```

## 3. Core Interfaces & Domain Types

### `forecasting/models.py` (Leaf module — depends only on `forecast_data.models` + stdlib)

All types are frozen dataclasses (`slots=True` on point records) that reject invalid states at construction time (bad slugs, unaligned 5m timestamps, booleans where ints/floats are expected, non-finite floats, out-of-range quantiles, lookahead timestamps).

- **`SeriesRef(source: str, level: str, key: str | None = None, cohort_before_utc: int | None = None)`**
  - Validates `source` (`validate_source_id`), `level` (`validate_identifier`), non-empty trimmed `key` if given, aligned 5m `cohort_before_utc` if given.
  - Enforces reserved-level invariants: `entity` requires `key` and forbids `cohort_before_utc`; `fixed_cohort` requires `cohort_before_utc` and forbids `key`; `fleet_total` / `per_active_mean` forbid both `key` and `cohort_before_utc`.
  - Property `canonical_id: str` for deterministic logging/keys.
- **`HistorySpec(lookback_seconds: int = 3600, covariates: tuple[str, ...] = (), include_children: bool = False, children_lookback_seconds: int | None = None)`**
  - `lookback_seconds`: non-negative multiple of `INTERVAL_SECONDS` (`300`).
  - `covariates`: validated unique identifier slugs.
  - `children_lookback_seconds`: optional non-negative multiple of `300` (`<= lookback_seconds`) used to cap child history memory when `include_children=True`; must be `None` when `include_children=False`.
  - Derived property `effective_children_lookback_seconds: int` (`0` if not `include_children`, else `children_lookback_seconds` or `lookback_seconds`).
- **`HistoryPoint(timestamp_utc: int, load_kw: float | None, active_entities: int)`**
  - Aligned 5m UTC timestamp; signed finite `load_kw` when present; enforces `(load_kw is None) == (active_entities == 0)`.
- **`CovariatePoint(timestamp_utc: int, value: float)`**
  - Aligned 5m UTC timestamp and finite float value.
- **`SeriesHistory(series: SeriesRef, start_utc: int, as_of_utc: int, points: tuple[HistoryPoint, ...], covariates: tuple[tuple[str, tuple[CovariatePoint, ...]], ...] = ())`**
  - Validates strictly ascending timestamps with `start_utc <= ts <= as_of_utc` across both `points` and every covariate series (empty window `start_utc == as_of_utc + 300` allowed when `lookback_seconds == 0`).
  - Helpers/properties: `latest_valid -> HistoryPoint | None`, `valid_count -> int`, `covariate_names -> tuple[str, ...]`, `covariate(name) -> tuple[CovariatePoint, ...]`, `as_dense_grid() -> tuple[HistoryPoint, ...]` (materializes uniform 5m grid with `HistoryPoint(ts, None, 0)` for absent slots on demand without bloating default memory).
- **`ForecastContext(series: SeriesRef, as_of_utc: int, timezone: str, target: SeriesHistory, children: tuple[SeriesHistory, ...] = (), cohort_size: int | None = None)`**
  - Validates IANA `timezone`, `target.series == series`, `target.as_of_utc <= as_of_utc`, and every child is a unique `entity` series in the same source with `child.as_of_utc <= as_of_utc`. **Structurally prevents lookahead leakage.**
- **`ForecastRequest(origin_utc: int, horizon_seconds: int = 3600, target_quantile: float = 0.999)`**
  - `origin_utc`: aligned 5m UTC; `horizon_seconds`: positive multiple of `300`; `target_quantile`: finite float strictly in `(0.0, 1.0)`.
  - Derived properties: `target_utc -> origin_utc + horizon_seconds`, `horizon_steps -> horizon_seconds // 300`.
- **`Forecast(series: SeriesRef, origin_utc: int, horizon_seconds: int, target_quantile: float, predicted_kw: float, model_name: str, model_version: str = "1", metadata: tuple[tuple[str, str], ...] = ())`**
  - Validates all fields and finite signed `predicted_kw`.
  - Derived properties: `target_utc -> origin_utc + horizon_seconds`, `metadata_dict -> dict[str, str]`.
- **`ForecasterSpec(name: str, version: str, history: HistorySpec, description: str = "")`**
  - Immutable declarative metadata for any forecaster (paralleling `SourceSpec`).

### `forecasting/base.py` (Protocols & Shared Guard)

```python
@runtime_checkable
class Forecaster(Protocol):
    @property
    def spec(self) -> ForecasterSpec: ...

    def predict(
        self, context: ForecastContext, request: ForecastRequest
    ) -> Forecast | None: ...


@runtime_checkable
class TrainableForecaster(Forecaster, Protocol):
    @property
    def train_history(self) -> HistorySpec: ...

    def fit(
        self,
        training_context: ForecastContext,
        *,
        horizon_seconds: int,
        target_quantile: float = 0.999,
    ) -> Forecaster: ...
```

Plus a shared `validate_predict_inputs(context: ForecastContext, request: ForecastRequest) -> None` helper enforcing `context.as_of_utc <= request.origin_utc` (rejecting any future context relative to `origin_utc`).

### `forecasting/data_adapter.py` (Point-in-Time DuckDB Loader)

`DuckDbContextLoader(store: DuckDbParquetStore, specs: Sequence[SourceSpec])` opens unified DuckDB views (`v_observations`, `v_covariates`, `v_entities`, `v_entity_hierarchy`) with zero concrete source imports:

- **`resolve_series(ref: SeriesRef) -> SeriesRef`**: validates `source`, `level`, `key`, `cohort_before_utc` against `SourceSpec` (resolving `default_key` when `key is None`, e.g., `nz_emi/total` → `key="NZ"`).
- **`list_series(source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]`**: enumerates available series at any level (e.g., all `network` or `entity` series in `nz_emi`, or all `entity` series in `heatpump`).
- **`load_context(series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext`**:
  - Window bounds: `end_utc = as_of_utc + INTERVAL_SECONDS`, `start_utc = max(0, end_utc - history_spec.lookback_seconds)` so SQL `timestamp_utc >= start_utc AND timestamp_utc < end_utc` returns **strictly `timestamp_utc <= as_of_utc`** (exact `lookback_seconds // 300` slots).
  - Preserves raw `load_kw` (`None` if all entities at a slot have `is_missing=True`) and exact integer `active_entities` — zero silent forward-fill.
  - Aggregates covariates using `SourceSpec.covariate_map` (`AVG` for `RollupAgg.AVG` or `per_active_mean`, `SUM` otherwise) and validates all requested covariate names up front.
  - Applies effective-dated `v_entity_hierarchy` matching (`include_in_parent_rollup = 1` in `spec.timezone`, matching `AnalyticsService`).
  - When `history_spec.include_children=True`, loads leaf `entity` histories (and requested covariates) belonging to the target group over `effective_children_lookback_seconds` (empty tuple if target is already `entity`).
- **`load_actual(series: SeriesRef, target_utc: int) -> HistoryPoint | None`**:
  - Fetches the realized 5-minute observation at `target_utc` using the exact same series query semantics (used to verify target alignment and directly reusable by upcoming evaluation/backtest issues).

### `forecasting/baselines/persistence.py` & `forecasting/registry.py`

- **`PersistenceForecaster(max_staleness_seconds: int = 3600)`**:
  - Declares `ForecasterSpec(name="persistence", version="1", history=HistorySpec(lookback_seconds=max_staleness_seconds), ...)`.
  - Returns the latest non-missing `load_kw` within `max_staleness_seconds` of `request.origin_utc` (surviving minor missingness/poll lag), recording `source_timestamp_utc` and `staleness_seconds` in `Forecast.metadata`.
  - Returns `None` only when no non-missing reading exists within the staleness window.
- **`ForecasterRegistry`** & **`default_registry()`**:
  - Mirrors `SourceRegistry` (`register`, `names`, `specs`, `get_spec`, `create(name, params=None)`), pre-registering `"persistence"`.

## 4. Boundary Test Plan (Strict Red-Green-Refactor TDD, `unittest`, Zero Mocking Frameworks)

Tests live in `forecasting/tests/` and use real temp-dir `DuckDbParquetStore` + `StateDb` fixtures and tiny synthetic `SourceSpec`s (no mocking frameworks).

| Test Module | Key Boundary Cases |
|---|---|
| `test_models.py` | Rejects bad slugs, bools, NaN/Inf, unaligned 5m timestamps, out-of-range quantiles (`<=0`, `>=1`), `children_lookback_seconds` without `include_children` or exceeding `lookback_seconds`, inconsistent `(load_kw, active_entities)`, non-ascending timestamps, and any observation/covariate timestamp `> as_of_utc`; verifies `as_dense_grid()`, `latest_valid`, `target_utc`, `canonical_id`, signed/negative `load_kw`. |
| `test_data_adapter.py` | End-to-end against real temp DuckDB/Parquet + SQLite WAL store across: (a) hierarchical source (`nz_emi`-like: `network`, `total` default key, `entity`, effective-dated hierarchy, `include_in_parent_rollup=0` exclusion, `include_children=True` with capped `children_lookback_seconds`), (b) fleet source (`heatpump`-like: `fleet_total`, `per_active_mean`, `fixed_cohort` with `cohort_size`, `entity`, `include_children=True`), (c) synthetic 3rd `SourceSpec` proving dataset extensibility; verifies **zero lookahead leakage** (future rows at `as_of_utc + 300` never leak into target, covariates, or children), raw `None` preservation on `is_missing` slots, covariate `SUM`/`AVG` rollups, `list_series`, and `load_actual`. |
| `test_persistence.py` | Exact match at `origin_utc`; non-`None` prediction surviving missing/stale trailing ticks within `max_staleness_seconds` (checks `staleness_seconds` metadata); abstains (`None`) when all points missing, empty history, or latest valid reading exceeds `max_staleness_seconds`; preserves negative/zero `load_kw`; works for arbitrary `horizon_seconds` (`3600`, `86400`) and `target_quantile`; rejects `context.as_of_utc > request.origin_utc`. |
| `test_registry.py` | Duplicate registration rejected; unknown model rejected; `default_registry()` creates `PersistenceForecaster` with default and overridden `max_staleness_seconds`; verifies `Forecaster` vs `TrainableForecaster` runtime protocol checks with a tiny in-test trainable stub. |

## 5. CI Note & Follow-Up Scope

- **CI workflow (owner follow-up)**: Because the agent does not modify `.github/workflows/`, please add a `forecasting` step to `.github/workflows/tests.yml` after/alongside the PR:
  ```yaml
      - name: forecasting
        run: python3 -m unittest discover -v -s forecasting/tests -t .
  ```
- **Follow-up issues (out of scope for #31)**:
  1. Objective functions (asymmetric pinball / 99.9% capacity-coverage scoring & handling missing actuals / signed loads).
  2. Walk-forward backtest runner (sliding windows over cached DuckDB spans + `TrainableForecaster` refit cadence + live vs reconciled fidelity).
  3. Real-time forecast runner, persistence of issued forecasts, and additional forecasting models (seasonal naive, quantile GBDT, foundation models, hierarchical/child-aware models).
