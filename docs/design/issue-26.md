# Issue #26: Pluggable Data Source Refactor & Uniform Schema (v2)

Status: **draft — awaiting approval**

## 1. Summary & Recommendations

Refactor `forecast_data` so every data source implements one `DataSource` protocol and writes observations, covariates, entities, and hierarchy mappings in a single source-agnostic schema. Adding a future source (e.g., CAISO, Elexon, ERCOT) will require **one new adapter module + one registry entry**, with zero schema, storage, ingestion, analytics, CLI, or UI edits.

| Decision | Recommendation (Confirmed) | Why |
|---|---|---|
| **Source contract** | `DataSource` protocol + frozen `SourceSpec` + `SourceRegistry` | Decouples `ingest`, `analytics`, `cli`, and `web` from concrete sources |
| **Covariate schema** | Tall numeric `(timestamp_utc, source, entity_id, name, value, quality)` in SQLite & Parquet | Zero DDL/Parquet changes for new metrics; one Hive-partitioned `v_covariates` view |
| **Hierarchy & audit** | Generalized `entity_hierarchy` table + `(source, trading_date)` PK on `reconciliation_audit` | Any hierarchical or flat source works without NZ-specific tables or joins |
| **Migration strategy** | Clean v2 schema cutover guarded by `schema_meta` version check | No legacy dual-read complexity; existing data dir can be wiped and backfilled cleanly |
| **Downstream scope** | End-to-end registry-driven (`models` → `state` → `storage` → `ingest` → `analytics` → `cli` & `web`) | New sources appear automatically in CLI choices, `/api/*`, and web dropdowns |

## 2. Architecture Visuals

### Strict One-Way Module DAG

Core storage, ingestion, analytics, and web layers depend **only** on `models` and `sources/base` — never on `nz_emi` or `heatpump`.

```mermaid
flowchart TD
  CLI["cli.py"] --> REG["sources/registry.py"]
  CLI --> ING["ingest.py"]
  CLI --> WEB["web/app.py"]
  CLI --> BKP["backup.py"]
  REG --> NZ["sources/nz_emi.py (+ common/hist/live)"]
  REG --> HP["sources/heatpump.py"]
  NZ --> BASE["sources/base.py"]
  HP --> BASE
  NZ --> HTTP["boundaries/http.py"]
  HP --> HTTP
  ING --> BASE
  ING --> STATE["state.py"]
  ING --> STORE["storage/duckdb_store.py"]
  ING --> CLK["boundaries/clock.py"]
  WEB --> ANA["analytics.py"]
  ANA --> STORE
  ANA --> CLK
  BKP --> STATE
  BKP --> STORE
  BKP --> OBJ["boundaries/object_store.py"]
  BKP --> CLK
  BASE --> MOD["models.py (leaf: stdlib only)"]
  STATE --> MOD
  STORE --> MOD
  ANA --> MOD
```

### Uniform Ingestion & Query Data Flow

```mermaid
flowchart LR
  SRC["DataSource Adapter"] -->|"SourceBatch (obs, covs, entities)"| ING["IngestService"]
  SRC -->|"CatalogBatch (entities, hierarchy)"| ING
  ING --> SQL[("state.sqlite v2 (WAL)")]
  SQL -->|"compact_from_sqlite"| PQ[("Hive Parquet zstd (source/year/month)")]
  SQL --> VIEW["DuckDB Views: v_observations, v_covariates, v_entities, v_entity_hierarchy"]
  PQ --> VIEW
  VIEW --> ANA["AnalyticsService + SourceSpec"]
  ANA --> UI["CLI & Web Explorer (/api/sources, /api/*)"]
```

## 3. Core Interfaces (`models.py`, `sources/base.py`, `sources/registry.py`)

### Domain Types (`models.py`)
- Replace closed `Source` enum with validated slug `validate_source_id(str)` (`^[a-z][a-z0-9_]{0,63}$`); move NZ-only `Island` and `ReconciliationType` to `sources/nz_emi_common.py`.
- **`Covariate(timestamp_utc, source, entity_id, name, value: float, quality)`** — finite float required; absent metrics omitted; sparse boolean flags (e.g., NZ `is_dead`, `is_disconnected`) emitted as `1.0` when true.
- **`HierarchyEntry(source, entity_id, level, group_key, start_date, end_date=None, include_in_parent_rollup=True)`** — effective-dated rollup edge.
- **`SourceSpec`** (frozen metadata): `source_id`, `display_name`, `timezone`, `earliest_date`, `covariates: tuple[CovariateSpec, ...]`, `hierarchy_levels: tuple[HierarchyLevel, ...]`, `entity_level_label`, `supports_fleet_modes`, `supports_live`, `supports_reconcile`, `default_workers`, `attribution`.
  - `CovariateSpec(name, label, rollup: RollupAgg, plot_enabled=True)` drives both DuckDB aggregation (`SUM` for additive kW metrics unless `per_active_mean`; `AVG` for prices/temperatures) and UI labels.
- **`SourceBatch(observations, covariates, entities)`** and **`CatalogBatch(entities, hierarchy)`**.

### `DataSource` Protocol (`sources/base.py`)

```python
class DataSource(Protocol):
    @property
    def spec(self) -> SourceSpec: ...
    def fetch_catalog(self) -> CatalogBatch: ...
    def plan_backfill(
        self, start_date: date, end_date: date, *, entity_ids: Sequence[str] | None, workers: int
    ) -> BackfillPlan: ...
    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch: ...
    def fetch_live(self, ctx: PollContext) -> PollBatch: ...
    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]: ...
    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None: ...
```

| Adapter | Natural Backfill Unit | Hierarchy / Fleet | Live & Reconcile |
|---|---|---|---|
| **`NzEmiSource`** (wraps `NzEmiHistoricalClient` + optional `NzEmiLiveClient`) | 1 NZ trading day (`YYYY-MM-DD`) | Emits `total` (`NZ`), `island`, `region`, `network` rows with `include_in_parent_rollup=False` for `EN`/`NP`; leaf `entity` = `GXP / POC` | Live OData cursor poll (`SourceAuthError` if key absent); daily CSV reconcile with parity audit |
| **`HeatpumpSource`** (wraps `HeatpumpClient`) | 30-day aligned chunk per system (`<sid>:<start>:<end>`) | Flat (`hierarchy_levels=()`, `supports_fleet_modes=True`: `fleet_total`, `per_active_mean`, `fixed_cohort`, `entity`) | Live 30m active-system poll across worker pool; no daily reconcile |

**`SourceRegistry`** (`sources/registry.py`) registers factories + specs, exposing `default_source_specs()` (for read-only `AnalyticsService` / `web`) and `create_default_sources(http, env)` (for `IngestService` / `cli`).

## 4. Uniform Database & Parquet Schema (v2 Cutover)

- **Schema guard (`schema_meta`)**: `state.sqlite` stores `('schema_version', '2')`. Opening an unversioned v1 DB or v1 wide Parquet partition raises `SchemaVersionError` with instructions to delete the old data directory and re-run backfill. `BackupService.verify()` enforces v2 before swapping any restore.
- **`live_observations` & `entities` & `checkpoints` & `ingest_runs` & `backup_history`**: unchanged columns (`source` is validated slug `TEXT`).
- **`live_covariates` (SQLite)**: `(timestamp_utc, source, entity_id, name, value, quality)` with `PRIMARY KEY (source, entity_id, timestamp_utc, name) WITHOUT ROWID` and `reconciled`-wins-over-`live` upsert.
- **`parquet/covariates/source=<id>/year=<YYYY>/month=<MM>/part.parquet`**: columns `(timestamp_utc BIGINT, entity_id VARCHAR, name VARCHAR, value DOUBLE, quality VARCHAR)`, deduplicated on `(entity_id, timestamp_utc, name)` (`reconciled` wins), sorted by `(name, entity_id, timestamp_utc)` for fast single-covariate predicate pushdown and high compression.
- **`entity_hierarchy` (SQLite)**: `(source, entity_id, level, group_key, start_date, end_date, include_in_parent_rollup)` with `PRIMARY KEY (source, entity_id, level, start_date, group_key) WITHOUT ROWID`. `replace_entity_hierarchy(source, rows)` replaces only that source's rows.
- **`reconciliation_audit` (SQLite)**: `PRIMARY KEY (source, trading_date) WITHOUT ROWID` (adds `source` column).
- **DuckDB views**: `v_covariates` uses one source-agnostic Hive glob (`parquet/covariates/source=*/year=*/month=*/part.parquet`) unioned with `state_db.live_covariates`; `v_entity_hierarchy` replaces `v_nz_hierarchy`.

## 5. End-to-End Wiring & Boundary Test Plan

All tests follow strict Red-Green-Refactor TDD using hand-written fakes only at external boundaries (HTTP, filesystem, clock, object store — no mocking frameworks).

| Module | Refactoring Scope | Key Boundary Test Cases |
|---|---|---|
| `models.py` | `validate_source_id`, `Covariate`, `HierarchyEntry`, `SourceSpec`, `SourceBatch`, `CatalogBatch` | Rejects bad slugs/NaN/bool/unaligned ts; validates `SourceSpec` invariants and date ranges |
| `sources/{base,nz_emi*,heatpump,registry}.py` | Implement `DataSource` on `NzEmiSource` & `HeatpumpSource` (keeping pure parsers intact); add `SourceRegistry` | Contract test suite run against *both* adapters + a tiny fake 3rd `DataSource`; verifies sparse flag covariates, NZ `total`+3-level hierarchy `EN` exclusion, HPM chunk planning |
| `state.py` & `storage/duckdb_store.py` | Tall `live_covariates`, `entity_hierarchy`, `schema_meta` v2 guard, generic `write_covariates` / `query_hierarchy_rollup` / `query_fleet_aggregate` | Rejects v1 DB/Parquet with `SchemaVersionError`; `reconciled` beats `live` per `(entity, ts, name)`; `replace_entity_hierarchy` is source-isolated; generic rollup excludes `include_in_parent_rollup=0` |
| `ingest.py` & `backup.py` | Generic `IngestService(state, store, clock, sources)` with `backfill`, `poll`, `reconcile`; v2 check in `BackupService.verify` | Drives backfill/poll/reconcile with a fake `DataSource` (zero NZ/HPM imports); resumes checkpoints after fake HTTP error; records `(source, trading_date)` parity audit; blocks v1 restore |
| `analytics.py`, `cli.py`, `web/*` | Registry-driven `AnalyticsService(store, clock, specs)` with unified `level` grouping; `/api/sources` endpoint; dynamic `app.js`/`charts.js` dropdowns & labels; CLI `--source` from registry (preserving `--nz-days-back` & `--system-id` aliases for existing systemd units) | Works with a synthetic 3rd `SourceSpec` end-to-end through `AnalyticsService` + `/api/{sources,health,entities,series,stats,profile}` + CLI dispatch; `per_active_mean` uses `AVG` even on `SUM` covariates |

## 6. Delivery Plan (Incremental Commits ≤ 200 LOC)

Implement on `issue-26-data-source-refactor` in small, test-first commits (~100–180 LOC each):
1. `models.py` + `sources/base.py` + boundary tests.
2. `sources/nz_emi*.py`, `sources/heatpump.py`, `sources/registry.py` + shared `DataSource` contract tests.
3. `state.py` + `storage/duckdb_store.py` + `backup.py` (v2 schema cutover & verification) + tests.
4. `ingest.py` + `cli.py` (generic pipeline + backwards-compatible CLI flag aliases) + tests.
5. `analytics.py` + `web/app.py` + `web/static/{index.html,app.js,charts.js}` + tests & README updates.

**Cutover note (after PR merge on `agents-vm`)**: Stop timers, clear old v1 `/var/lib/forecast-data/{state.sqlite*,parquet}` (and old v1 backup prefix if desired), deploy code, and re-run `backfill` + `backup`.

## 7. Alternatives Considered (Brief)

- **`MAP(VARCHAR, DOUBLE)` / JSON covariates**: Fewer rows, but slower single-covariate scans and worse Parquet compression in DuckDB than tall `(name, value)` sorted by `name`.
- **Keep `nz_hierarchy` & wide Parquet**: Smaller diff today, but blocks adding any future grid/ISO source with its own regions or metrics without modifying storage SQL.
