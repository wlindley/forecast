# Issue #31: Forecast Interface, Point-in-Time Data Adapter & Persistence Baseline

Status: **draft (rev 2) — awaiting owner approval**

## 1. Summary & Confirmed Design Decisions

Define a minimal, extensible forecasting contract in a new top-level `forecasting/` package (strict one-way dependency `forecasting -> forecast_data`) supporting arbitrary electrical load series across any source's hierarchy, variable history lengths without lookahead leakage, configurable forward horizons, and capacity-planning quantiles (default `0.999`). Issue #31 delivers the core interfaces (`Forecaster`, `TrainableForecaster`, `ContextLoader`), both `DuckDbContextLoader` and `InMemoryContextLoader`, model registry, and trivial persistence baseline; objective functions, walk-forward backtesting, real-time scheduling, and additional models will follow in dedicated issues.

| Decision | Confirmed Choice | Rationale |
|---|---|---|
| **Target & output shape** | Single scalar `predicted_kw` at `target_utc = origin_utc + horizon_seconds`, with configurable `horizon_seconds` and `target_quantile` (default `0.999`) | Supports rolling capacity control without ramp-down lag (every 5m slot `t` has its own forecast made at `t - H`, and `horizon = 24h` tracks the diurnal curve instead of staying pinned to the daily peak). |
| **History & anti-leakage** | Declarative `HistorySpec` pushed by the runner as an immutable `ForecastContext` clamped strictly to `timestamp_utc <= as_of_utc` | Keeps forecasters pure (zero DB handles), makes lookahead leakage structurally impossible, simplifies testing, and bounds memory on `e2-medium` (3.8 GiB RAM). `HistoryView` can be added later only if needed. |
| **Data provider abstraction** | `ContextLoader` protocol in `forecasting.base`, implemented by `DuckDbContextLoader` and `InMemoryContextLoader` | Decouples runners/backtests/tests from DuckDB so tests can run purely in memory and future data providers (cached backtest windows, remote APIs, alternative stores) drop in cleanly. |
| **Hierarchy & extensibility** | Generic `SeriesRef(source, level, key, cohort_before_utc)` validated against `SourceSpec`, with optional child leaf-entity histories via `HistorySpec.include_children` | Works for `nz_emi` (`network`, `entity`, `region`, `island`, `total`), `heatpump` (`fixed_cohort`, `fleet_total`, `per_active_mean`, `entity`), and any future dataset with zero interface changes. |
| **Missingness & abstention** | Raw 5m points (`load_kw: float \| None`, `active_entities: int`, no silent forward-fill in loaders); `predict()` returns `Forecast \| None` | Forecasters see true staleness/dropouts and **may return a non-`None` `Forecast`** despite partial missingness (e.g., 15m poll lag or dropped ticks), returning `None` only when they truly cannot emit a defensible prediction. |
| **Lifecycle** | Separate `Forecaster` (`spec` + `predict`) and `TrainableForecaster` (`spec` + `train_history` + `fit(...) -> Forecaster`) protocols | Makes "unfitted model passed to `predict()`" impossible at the type level (Interface Segregation); stateless models implement only `Forecaster`, trainable blueprints return a fitted `Forecaster`, and hybrid models can implement both. |
| **Package layout** | New top-level `forecasting/` package (`forecasting -> forecast_data`, never reverse) | Keeps `forecast_data` focused on ingestion/storage/exploration and isolates modeling cleanly. |

## 2. Architecture & Strict One-Way Module DAG

Core models (like `PersistenceForecaster` and all future forecasters) and `InMemoryContextLoader` depend **only** on `forecasting.models` and `forecasting.base` — never on DuckDB, SQLite, or concrete `forecast_data` sources.

```mermaid
flowchart TD
  INIT["forecasting/__init__.py"] --> REG["forecasting/registry.py"]
  INIT --> ADP["forecasting/data_adapter.py"]
  INIT --> MEM["forecasting/in_memory_loader.py"]
  INIT --> BASE["forecasting/base.py"]
  INIT --> MOD["forecasting/models.py"]
  REG --> PERS["forecasting/baselines/persistence.py"]
  REG --> BASE
  REG --> MOD
  PERS --> BASE
  PERS --> MOD
  MEM --> BASE
  MEM --> MOD
  BASE --> MOD
  ADP --> BASE
  ADP --> MOD
  ADP --> FD_STORE["forecast_data/storage/duckdb_store.py"]
  ADP --> FD_MOD["forecast_data/models.py"]
  MOD --> FD_MOD
```

### Point-in-Time Data Flow

```mermaid
flowchart LR
  SPEC["Forecaster.spec.history (HistorySpec)"] --> LOADER["ContextLoader (DuckDbContextLoader / InMemoryContextLoader)"]
  STORE[("Backing Store (DuckDbParquetStore / In-Memory / Future Provider)")] --> LOADER
  LOADER -->|"ForecastContext (all ts <= as_of_utc)"| MODEL["Forecaster.predict(context, request)"]
  REQ["ForecastRequest (origin_utc, horizon_seconds, target_quantile)"] --> MODEL
  MODEL --> OUT["Forecast | None"]
```

## 3. Core Interfaces & Domain Types

### `forecasting/models.py` (Leaf module — depends only on `forecast_data.models` + stdlib)

All types are frozen dataclasses (`slots=True` on point records) that reject invalid states at construction time (bad slugs, unaligned 5m timestamps, booleans where ints/floats are expected, non-finite floats, out-of-range quantiles, lookahead timestamps).

#### Full `HistorySpec` interface

```python
@dataclass(frozen=True)
class HistorySpec:
    """Declarative point-in-time history requirements for a forecaster.

    Window semantics:
        `lookback_seconds` requests a contiguous span of 5-minute slots ending
        at `as_of_utc` (inclusive):
          - `lookback_seconds == 0`    -> 0 slots (empty history)
          - `lookback_seconds == 300`  -> 1 slot: `[as_of_utc]`
          - `lookback_seconds == 3600` -> 12 slots: `[as_of_utc - 3300, ..., as_of_utc]`
        All delivered observations and covariates satisfy `timestamp_utc <= as_of_utc`.
    """

    lookback_seconds: int = 3600
    covariates: tuple[str, ...] = ()
    include_children: bool = False
    children_lookback_seconds: int | None = None

    def __post_init__(self) -> None:
        # Enforces:
        # - lookback_seconds: non-negative int (not bool), multiple of INTERVAL_SECONDS (300)
        # - covariates: tuple of unique validated identifier slugs
        # - include_children: bool
        # - children_lookback_seconds: None when include_children is False;
        #   otherwise non-negative multiple of 300 and <= lookback_seconds
        ...

    @property
    def lookback_steps(self) -> int:
        return self.lookback_seconds // INTERVAL_SECONDS

    @property
    def effective_children_lookback_seconds(self) -> int:
        if not self.include_children:
            return 0
        if self.children_lookback_seconds is not None:
            return self.children_lookback_seconds
        return self.lookback_seconds
```

#### Supporting immutable value types in `forecasting/models.py`

- **`SeriesRef(source: str, level: str, key: str | None = None, cohort_before_utc: int | None = None)`**
  - Validates `source` (`validate_source_id`), `level` (`validate_identifier`), non-empty trimmed `key` if given, aligned 5m `cohort_before_utc` if given.
  - Enforces reserved-level invariants: `entity` requires `key` and forbids `cohort_before_utc`; `fixed_cohort` requires `cohort_before_utc` and forbids `key`; `fleet_total` / `per_active_mean` forbid both `key` and `cohort_before_utc`.
  - Property `canonical_id: str` for deterministic logging/keys.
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

### `forecasting/base.py` (Protocols & Shared Guards)

```python
@runtime_checkable
class Forecaster(Protocol):
    """Stateless or already-fitted single-series point/quantile forecaster."""

    @property
    def spec(self) -> ForecasterSpec:
        """Declarative metadata (name, version, inference `HistorySpec`, description)."""
        ...

    def predict(
        self,
        context: ForecastContext,
        request: ForecastRequest,
    ) -> Forecast | None:
        """Predict load_kw at `request.target_utc`, or return `None` to abstain.

        Contract:
        - Pure function (no mutation of `self`, no DB/network/clock I/O).
        - Calls `validate_predict_inputs(context, request)` so lookahead
          contexts (`context.as_of_utc > request.origin_utc`) raise `ValueError`.
        - May (and is encouraged to) return a non-`None` `Forecast` despite
          partial missingness; returns `None` only when unable to emit a
          defensible forecast.
        """
        ...


@runtime_checkable
class TrainableForecaster(Protocol):
    """Unfitted model blueprint that fits on historical context to produce a `Forecaster`.

    Intentionally separate from `Forecaster` so an unfitted model cannot be
    passed directly to a prediction runner (zero runtime "NotFittedError" states).
    Models supporting both zero-shot prediction and optional fitting may implement
    both protocols.
    """

    @property
    def spec(self) -> ForecasterSpec:
        """Declarative metadata and inference-time `HistorySpec` of the fitted model."""
        ...

    @property
    def train_history(self) -> HistorySpec:
        """History required by `fit()` (often much longer than `spec.history`)."""
        ...

    def fit(
        self,
        training_context: ForecastContext,
        *,
        horizon_seconds: int,
        target_quantile: float = 0.999,
    ) -> Forecaster:
        """Fit using only data in `training_context` (strictly <= `as_of_utc`).

        Must not mutate `self`; returns an immutable fitted `Forecaster`.
        Calls `validate_fit_inputs(training_context, horizon_seconds=..., target_quantile=...)`.
        """
        ...


@runtime_checkable
class ContextLoader(Protocol):
    """Point-in-time read-only data provider for forecasters, backtests, and runners."""

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        """Validate `ref` against source metadata and fill any default key."""
        ...

    def list_series(
        self,
        source: str,
        level: str,
        *,
        cohort_before_utc: int | None = None,
    ) -> tuple[SeriesRef, ...]:
        """Return available canonical `SeriesRef`s at `(source, level)`."""
        ...

    def load_context(
        self,
        series: SeriesRef,
        as_of_utc: int,
        history_spec: HistorySpec,
    ) -> ForecastContext:
        """Load point-in-time history strictly clamped to `timestamp_utc <= as_of_utc`."""
        ...

    def load_actual(
        self,
        series: SeriesRef,
        target_utc: int,
    ) -> HistoryPoint | None:
        """Load the realized 5-minute observation at `target_utc`, or `None` if absent."""
        ...
```

Plus two shared input-validation helpers in `forecasting/base.py`:
- `validate_predict_inputs(context: ForecastContext, request: ForecastRequest) -> None`: enforces types and `context.as_of_utc <= request.origin_utc`.
- `validate_fit_inputs(training_context: ForecastContext, *, horizon_seconds: int, target_quantile: float) -> None`: enforces types, aligned positive `horizon_seconds`, and `target_quantile` in `(0.0, 1.0)`.

### `forecasting/data_adapter.py` (`DuckDbContextLoader` implementing `ContextLoader`)

`DuckDbContextLoader(store: DuckDbParquetStore, specs: Sequence[SourceSpec])` implements `ContextLoader` over unified DuckDB views (`v_observations`, `v_covariates`, `v_entities`, `v_entity_hierarchy`) with zero concrete source imports:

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

### `forecasting/in_memory_loader.py` (`InMemoryContextLoader` implementing `ContextLoader`)

Pure-Python `ContextLoader` implementation with zero DuckDB/SQLite dependencies:
- Constructed from immutable `InMemorySeriesData(series, timezone, points=(), covariates=(), children=(), cohort_size=None)` entries plus optional `default_keys: Mapping[tuple[str, str], str]`.
- Enforces the exact same windowing (`start_utc <= ts <= as_of_utc`), raw `None` preservation, covariate validation, child lookback capping, `resolve_series`, `list_series`, and `load_actual` semantics as `DuckDbContextLoader`.
- Immediately usable in fast unit tests and reusable later as an in-memory sliding-window provider for walk-forward backtests.

### `forecasting/baselines/persistence.py` & `forecasting/registry.py`

- **`PersistenceForecaster(max_staleness_seconds: int = 3600)`**:
  - Declares `ForecasterSpec(name="persistence", version="1", history=HistorySpec(lookback_seconds=max_staleness_seconds + INTERVAL_SECONDS), ...)`. Adding `INTERVAL_SECONDS` ensures `max_staleness_seconds=0` fetches `[origin_utc]` (1 slot) and any reading at exact staleness `== max_staleness_seconds` is included in the window.
  - Returns the latest non-missing `load_kw` within `max_staleness_seconds` of `request.origin_utc` (surviving minor missingness/poll lag), recording `source_timestamp_utc` and `staleness_seconds` in `Forecast.metadata`.
  - Returns `None` only when no non-missing reading exists within the staleness window.
- **`ForecasterRegistry`** & **`default_registry()`**:
  - Mirrors `SourceRegistry` (`register`, `names`, `specs`, `get_spec`, `create(name, params=None) -> Forecaster | TrainableForecaster`), pre-registering `"persistence"`.

## 4. Boundary Test Plan (Strict Red-Green-Refactor TDD, `unittest`, Zero Mocking Frameworks)

Tests live in `forecasting/tests/` and use real temp-dir `DuckDbParquetStore` + `StateDb` fixtures, `InMemoryContextLoader`, and tiny synthetic `SourceSpec`s (no mocking frameworks).

| Test Module | Key Boundary Cases |
|---|---|
| `test_models.py` | Rejects bad slugs, bools, NaN/Inf, unaligned 5m timestamps, out-of-range quantiles (`<=0`, `>=1`), `children_lookback_seconds` without `include_children` or exceeding `lookback_seconds`, inconsistent `(load_kw, active_entities)`, non-ascending timestamps, and any observation/covariate timestamp `> as_of_utc`; verifies `as_dense_grid()`, `latest_valid`, `target_utc`, `canonical_id`, signed/negative `load_kw`. |
| `test_in_memory_loader.py` | `InMemoryContextLoader` satisfies `isinstance(..., ContextLoader)`; window clamping (`<= as_of_utc`, zero lookahead leakage on target/covariates/children), `lookback_seconds=0`, `children_lookback_seconds` capping, raw `None` preservation, `resolve_series` with default keys, `list_series`, `load_actual`, unknown series/covariate rejection. |
| `test_data_adapter.py` | `DuckDbContextLoader` satisfies `isinstance(..., ContextLoader)` and passes shared `ContextLoader` contract checks against real temp DuckDB/Parquet + SQLite WAL store across: (a) hierarchical source (`nz_emi`-like: `network`, `total` default key, `entity`, effective-dated hierarchy, `include_in_parent_rollup=0` exclusion, `include_children=True` with capped `children_lookback_seconds`), (b) fleet source (`heatpump`-like: `fleet_total`, `per_active_mean`, `fixed_cohort` with `cohort_size`, `entity`, `include_children=True`), (c) synthetic 3rd `SourceSpec` proving dataset extensibility; verifies **zero lookahead leakage** (future rows at `as_of_utc + 300` never leak into target, covariates, or children), raw `None` preservation on `is_missing` slots, covariate `SUM`/`AVG` rollups, `list_series`, and `load_actual`. |
| `test_persistence.py` | Exact match at `origin_utc` (including `max_staleness_seconds=0`); non-`None` prediction surviving missing/stale trailing ticks up to and including `staleness == max_staleness_seconds` (checks `staleness_seconds` metadata); abstains (`None`) when all points missing, empty history, or latest valid reading exceeds `max_staleness_seconds`; preserves negative/zero `load_kw`; works for arbitrary `horizon_seconds` (`3600`, `86400`) and `target_quantile`; rejects `context.as_of_utc > request.origin_utc`. |
| `test_registry.py` | Duplicate registration rejected; unknown model rejected; `default_registry()` creates `PersistenceForecaster` with default and overridden `max_staleness_seconds`; verifies `Forecaster` vs `TrainableForecaster` runtime protocol separation (unfitted trainable stub satisfies `TrainableForecaster` and NOT `Forecaster`; `fit()` returns a `Forecaster`) and `validate_fit_inputs`. |

## 5. CI Test Automation Plan & Follow-Up Scope

### Safe CI Test Runner (`tools/run_tests.py`)
Because the agent never modifies `.github/workflows/`, we eliminate manual CI edits permanently with a one-time switch to a repo-owned stdlib test runner:

1. **Add `tools/run_tests.py`** (with unit tests in `tools/tests/test_run_tests.py`):
   - Auto-discovers every `tests/` directory containing `test_*.py` across the repo (ignoring `.git`, `__pycache__`, hidden dirs, virtualenvs), so adding `forecasting/tests/` or future packages requires **zero** workflow or script edits.
   - Keeps a small explicit `TOP_LEVEL_DIRS` override map for existing non-root subpackages (`tools/issue_agent/tests -> tools`, `infra/budget-guard/tests -> infra/budget-guard`, `infra/webhook-dispatch/tests -> infra/webhook-dispatch`), defaulting standard packages (`forecast_data/tests`, `forecasting/tests`, etc.) to repo root `.`.
   - Runs each suite in an isolated `python3 -m unittest discover -v ...` subprocess, verifies every suite ran `> 0` tests, and asserts a core required suite set was discovered (preventing silent test-drop regressions).
2. **One-time owner edit to `.github/workflows/tests.yml`**:
   Replace the per-suite steps in `unit-tests` with:
   ```yaml
      - name: install deps
        run: pip install -r requirements.txt
      - name: run all unit tests
        run: python3 tools/run_tests.py
   ```
   This keeps the exact `unit-tests` job name (guarded by `infra/github/tests/test_ruleset.py`), `ubuntu-latest`, `permissions: contents: read`, and zero secrets. Any future change to `tools/run_tests.py` still goes through normal PR review.

### Follow-Up Issues (out of scope for #31)
1. Objective functions (asymmetric pinball / 99.9% capacity-coverage scoring & handling missing actuals / signed loads).
2. Walk-forward backtest runner (sliding windows over cached DuckDB spans via `InMemoryContextLoader` + `TrainableForecaster` refit cadence + live vs reconciled fidelity).
3. Real-time forecast runner, persistence of issued forecasts, and additional forecasting models (seasonal naive, quantile GBDT, foundation models, hierarchical/child-aware models).
