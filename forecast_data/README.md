# `forecast_data`

Electrical load data ingestion, local DuckDB/Parquet + SQLite WAL storage (v2),
GCS backup/restore, and local exploration server for pluggable 5-minute (`300s`
UTC) datasets (design: [`docs/design/issue-26.md`](../docs/design/issue-26.md),
initial pipeline: [`docs/design/issue-12.md`](../docs/design/issue-12.md)).

## Consumer / User Guide

### Running tests
```bash
python3 -m pip install -r requirements.txt
python3 tools/run_tests.py forecast_data/tests
```
`models` and `boundaries/object_store` depend only on `forecast_common` and the
Python 3.12 standard library. `boundaries/http` uses `requests` + `urllib3`, and
storage/analytics modules use `duckdb` (all pinned in
[`requirements.txt`](../requirements.txt)).

### Core models (`forecast_data.models`)
- Source-agnostic leaf module (`SCHEMA_VERSION = 2`, `SchemaVersionError`).
  Source slugs are validated via `validate_source_id` (`^[a-z][a-z0-9_]{0,63}$`).
- All observation and covariate timestamps are integer UTC epoch seconds aligned
  to `INTERVAL_SECONDS = 300`. Use `align_5m_floor` / `align_5m_ceil` before
  requesting external ranges and `utc_grid_5m(start, end)` for half-open
  `[start, end)` grids (288 slots/day normal; 276/300 on NZ DST transitions).
- Power units are canonicalized to signed kilowatts (`mw_to_kw`, `w_to_kw`);
  negative net injection is preserved.
- `Observation` enforces `is_missing=True` iff `load_kw is None`.
- `Covariate` stores tall numeric metrics `(timestamp_utc, source, entity_id, name, value, quality)`.
- `HierarchyEntry` stores effective-dated entity-to-group rollup edges with
  `include_in_parent_rollup` (excluding embedded nodes from parent sums).
- `SourceSpec`, `CovariateSpec`, `HierarchyLevel`, `SourceBatch`, and
  `CatalogBatch` declaratively describe any pluggable data source.

### External boundaries (`forecast_data.boundaries`)
- `HttpClient` / `RequestsHttpClient`: single-method `get(...) -> bytes`
  thread-safe wrapper with per-thread pooled `requests.Session` +
  `urllib3.util.retry.Retry` (retries `429`/`5xx`/transport errors with
  exponential backoff and `Retry-After`; raises standard `requests.HTTPError` /
  `requests.RequestException`).
- `ObjectStore` / `GcsCliObjectStore`: thin 3-method (`rsync`, `cp`, `ls`)
  wrapper over `gcloud storage` via `subprocess.run` (propagates standard
  `subprocess.CalledProcessError`).

### Pluggable upstream sources (`forecast_data.sources`)
- `base` (`DataSource`, `SourceAuthError`, `BackfillPlan`, `BackfillUnit`,
  `PollContext`, `PollBatch`, `ReconcileUnit`): common protocol implemented by
  every upstream data source.
- `registry` (`SourceRegistry`, `default_registry`, `default_source_specs`,
  `create_default_sources`): single registration point for built-in sources.
  Adding a future source requires one adapter module + one `registry.register`
  entry, with zero changes to storage, ingestion, analytics, CLI, or web UI.
- `nz_emi` (`NzEmiSource`, `NZ_EMI_SPEC`, `nsp_rows_to_catalog`) wrapping:
  - `nz_emi_common` (`NZ_TZ`, `Island`, `ReconciliationType`, `NzHierarchyRow`,
    `NzDispatchBatch`, `NzRtdAccumulator`, `decode_utf8_text`, `parse_optional_float`).
  - `nz_emi_hist` (`NzEmiHistoricalClient`, `parse_dispatch_csv`, `parse_nsp_csv`
    — validates required NSP headers, maps blank `Island` to `Island.UNKNOWN`,
    and skips isolated malformed rows up to `max(5, 5%)`).
  - `nz_emi_live` (`NzEmiLiveClient`, `NzEmiAuthError`, `parse_rtd_json`,
    `resolve_nz_interval_utc`).
- `heatpump` (`HeatpumpSource`, `HEATPUMP_SPEC`, `HeatpumpClient`,
  `parse_catalog`, `parse_available_feeds`, `parse_timeseries`, `chunk_utc_range`).

### Storage, ingestion & CLI (`state`, `storage`, `ingest`, `cli`)
- `state` (`StateDb`): SQLite WAL database (`$FORECAST_DATA_DIR/state.sqlite`,
  guarded by `schema_meta` v2) storing `live_observations`, tall
  `live_covariates`, `entities`, `entity_hierarchy`, `checkpoints`,
  source-keyed `reconciliation_audit`, `ingest_runs`, and `backup_history`.
  Upserts enforce `reconciled` winning over `live`.
- `storage/query_helpers` (`sql_quote`, `in_placeholders`, `query_cohort_size`,
  `ResolvedHierarchySpan`, `resolve_hierarchy_intervals`, `load_hier_map`,
  `hier_join_clauses`): shared DuckDB SQL quoting, cohort sizing, and disjoint
  hierarchy-span resolution used by both `analytics` and `forecasting.data_adapter`.
- `storage/duckdb_store` (`DuckDbParquetStore`, `ParquetBackfillWriter`):
  writes zstd-compressed Hive-partitioned Parquet
  (`parquet/{observations,covariates}/source=.../year=.../month=.../part.parquet`,
  covariates sorted by `(name, entity_id, timestamp_utc)`) atomically via
  temp-file + `os.replace`, supports direct disk-staged monthly backfill
  flushes (`open_backfill_writer`) and streaming SQLite compaction, exposes
  unified DuckDB views (`v_observations`, `v_covariates`, `v_entities`,
  `v_entity_hierarchy`), and transparently stages a cached private writable
  SQLite copy under `tempfile.gettempdir()` when querying read-only WAL stores
  (cleaned up via `weakref.finalize` or `close()`).
- `ingest` (`IngestService`): source-agnostic checkpointed `backfill` (streams
  completed months directly to Parquet before committing checkpoints, keeping
  `state.sqlite` small), live `poll`, and daily `reconcile` (refreshes catalogs
  with per-source fault isolation so dispatch reconciliation and Parquet
  compaction still proceed on catalog errors while exiting non-zero from the
  CLI, logs live-vs-historical parity deltas per `(source, trading_date)`, and
  compacts rows older than the 48h buffer to Parquet).
- `backup` (`BackupService`): compacts finalized SQLite rows, snapshots
  `state.sqlite` (and optional `forecasting.sqlite` when present) safely via
  `sqlite3.Connection.backup`, writes a SHA-256 `manifest.json` + `latest.json`,
  syncs Parquet incrementally to GCS via `ObjectStore.rsync`, and records
  `BackupRecord` in `backup_history`. `verify` and `restore` enforce schema v2 +
  SHA-256 + `PRAGMA integrity_check` before atomic swap with full rollback.
- `analytics` (`AnalyticsService`, `SeriesQuery`, `choose_resolution`,
  `resolve_hierarchy_intervals`): read-only `SourceSpec`-driven DuckDB
  analytical service over scoped Parquet + SQLite views with lightweight
  liveness (`get_liveness`), fingerprint-cached freshness (`get_health`,
  `get_source_bounds`), direct SQLite catalog reads (`list_entities`), disjoint
  pre-resolved hierarchy spans, single-pass `get_stats` (`24h`/`7d`/`selected`
  default, `windows="all"` for `30d`/`90d`/`1y`), and optional concurrency
  bounds (`max_concurrent_queries`).
- `web/app` (`create_server`, `ForecastHttpServer`) & `web/static/*`:
  localhost-only (`127.0.0.1:8080`) stdlib `ThreadingHTTPServer` exposing
  `/api/{sources,health,entities,series,stats,profile}` (with
  `/api/health?mode=liveness|full` for zero-scan deploy liveness probes,
  `/api/stats?windows=default|all|<list>`, JSON 500 error handling, and
  non-finite float sanitization), read-only
  `/api/snapshots/<section_id>` (serving validated JSON files up to 2 MiB from
  `$FORECAST_DATA_DIR/snapshots/<section_id>/latest.json`), and a zero-build
  metadata-driven Plotly.js explorer with independent progressive panel loading,
  `AbortController` cancellation, auto-selection of populated sources, and
  prepopulated UTC ISO start/end window inputs anchored to each source's latest data.
- `cli` (`python3 -m forecast_data.cli`): thin registry-driven CLI entrypoint
  (preserving `--nz-days-back` and `--system-id` aliases for systemd units):
  ```bash
  DATA_DIR=/var/lib/forecast-data
  PROJECT_ID=$(gcloud config get-value project)
  BUCKET="gs://${PROJECT_ID}-forecast-data"

  python3 -m forecast_data.cli --data-dir "$DATA_DIR" backfill --source all --start 2020-09-10
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" poll --source nz_emi
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" poll --source heatpump --workers 2
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" reconcile
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" backup --bucket "$BUCKET"
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" restore --bucket "$BUCKET" --snapshot latest --catch-up
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" verify
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" serve --host 127.0.0.1 --port 8080 --memory-limit-mb 256 --threads 2 --max-concurrent-queries 2
  ```

## Maintainer Guide

### Strict one-way DAG
- `models` → `forecast_common.validation`, stdlib
- `boundaries/object_store` → `forecast_common.subprocess_util`, stdlib
- `boundaries/http` → `requests`, `urllib3`
- `sources/base` → `models`
- `sources/nz_emi_common` → `models`
- `sources/{nz_emi_hist,nz_emi_live}` → `sources/{base,nz_emi_common}`, `models`, `boundaries/http`
- `sources/nz_emi` → `sources/{base,nz_emi_common,nz_emi_hist,nz_emi_live}`, `models`
- `sources/heatpump` → `sources/base`, `models`, `boundaries/http`
- `sources/registry` → `sources/{base,nz_emi*,heatpump}`, `models`, `boundaries/http`
- `state` → `models` (stdlib `sqlite3` only)
- `storage/query_helpers` → `models`, `duckdb`
- `storage/duckdb_store` → `storage/query_helpers`, `models`, `duckdb`
- `analytics` → `storage/{duckdb_store,query_helpers}`, `forecast_common.clock`, `models`, `duckdb`
- `web/app` → `analytics`, `models` (stdlib `http.server` only)
- `ingest` → `sources/base`, `storage/duckdb_store`, `state`, `forecast_common.clock`, `models`
- `backup` → `storage/duckdb_store`, `state`, `boundaries/object_store`, `forecast_common.{clock,files}`, `models`
- `cli` → `ingest`, `backup`, `analytics`, `web/app`, `storage/duckdb_store`, `state`, `sources/{base,registry}`, `boundaries/{http,object_store}`, `forecast_common.clock`, `models`

All layers accept minimal boundary protocols so unit tests run with simple
hand-written fakes (`forecast_data/tests/fakes.py`) and zero mocking frameworks.

## Data Attribution (CC BY 4.0)
- **HeatpumpMonitor.org / OpenEnergyMonitor** — licensed under CC BY 4.0.
- **New Zealand Electricity Authority (EMI)** — licensed under CC BY 4.0.
