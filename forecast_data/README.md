# `forecast_data`

Electrical load data ingestion, local DuckDB/Parquet + SQLite WAL storage,
GCS backup/restore, and local exploration server for two 5-minute (`300s` UTC)
datasets (design: [`docs/design/issue-12.md`](../docs/design/issue-12.md)).

## Consumer / User Guide

### Running tests
```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -v -s forecast_data/tests -t .
```
`models`, `boundaries/clock`, and `boundaries/object_store` depend only on the
Python 3.12 standard library. `boundaries/http` uses `requests` + `urllib3`, and
storage/analytics modules (PR 3+) use `duckdb` (all pinned in
[`requirements.txt`](../requirements.txt)).

### Core models (`forecast_data.models`)
- All observation and covariate timestamps are integer UTC epoch seconds aligned
  to `INTERVAL_SECONDS = 300`. Use `align_5m_floor` / `align_5m_ceil` before
  requesting external ranges and `utc_grid_5m(start, end)` for half-open
  `[start, end)` grids (288 slots/day normal; 276/300 on NZ DST transitions).
- Power units are canonicalized to signed kilowatts (`mw_to_kw`, `w_to_kw`);
  negative net injection is preserved.
- `Observation` enforces `is_missing=True` iff `load_kw is None`.
- `NzHierarchyRow.include_in_parent_rollup` excludes embedded networks (`EN`)
  from parent GXP rollups to prevent double-counting.

### External boundaries (`forecast_data.boundaries`)
- `Clock` / `SystemClock`: single-method UTC wall-clock (`now_utc()`).
- `HttpClient` / `RequestsHttpClient`: single-method `get(...) -> bytes` thin
  wrapper over `requests.Session` + `urllib3.util.retry.Retry` (retries
  `429`/`5xx`/transport errors with exponential backoff and `Retry-After`;
  raises standard `requests.HTTPError` / `requests.RequestException`).
- `ObjectStore` / `GcsCliObjectStore`: thin 3-method (`rsync`, `cp`, `ls`)
  wrapper over `gcloud storage` via `subprocess.run` (propagates standard
  `subprocess.CalledProcessError`).

### Upstream sources (`forecast_data.sources`)
- `nz_emi_common` (`NZ_TZ`, `NzDispatchBatch`, `NzRtdAccumulator`,
  `decode_utf8_text`, `parse_optional_float`): shared NZ EMI multi-unit POC
  aggregation, canonical batch container, and UTF-8/float parsing helpers used
  by both historical and live NZ EMI parsers.
- `nz_emi_hist` (`NzEmiHistoricalClient`, `parse_dispatch_csv`, `parse_nsp_csv`):
  unauthenticated daily RTD CSVs and `NetworkSupplyPointsTable` hierarchy;
  filters `CaseTypeCode=RTD`, sums multi-unit POCs (`ARI1102`), preserves
  signed loads and `+12:00`/`+13:00` DST offsets, and materializes skipped
  intervals as `is_missing=True` on the 288/276/300-slot NZ trading-day grid.
- `nz_emi_live` (`NzEmiLiveClient`, `parse_rtd_json`, `resolve_nz_interval_utc`):
  OData `$top`/`$skip` client using `Ocp-Apim-Subscription-Key`; disambiguates
  fall-back DST via UTC `RunDateTime` and raises `NzEmiAuthError` on `401`/`403`
  without leaking secrets.
- `heatpump` (`HeatpumpClient`, `parse_catalog`, `parse_available_feeds`,
  `parse_timeseries`, `chunk_utc_range`): aligns `[start, end)` to 300s
  multiples, splits into 30-day half-open chunks, converts W→kW, skips invalid
  systems, and maps missing/null slots to `is_missing=True`.

### Storage, ingestion & CLI (`state`, `storage`, `ingest`, `cli`)
- `state` (`StateDb`): SQLite WAL database (`$FORECAST_DATA_DIR/state.sqlite`)
  storing `live_observations`, `live_covariates`, `entities`, `nz_hierarchy`,
  `checkpoints`, `reconciliation_audit`, `ingest_runs`, and `backup_history`.
  Upserts enforce `reconciled` winning over `live`.
- `storage/duckdb_store` (`DuckDbParquetStore`): writes zstd-compressed
  Hive-partitioned Parquet (`parquet/{observations,covariates}/source=.../year=.../month=.../part.parquet`)
  atomically via temp-file + `os.replace`, compacts SQLite buffer rows to
  Parquet, exposes unified DuckDB views (`v_observations`, `v_covariates`,
  `v_entities`, `v_nz_hierarchy`), and queries NZ 4-level rollups (excluding
  embedded `EN`/`NP` nodes from parent sums) and HPM fleet/mean/fixed-cohort
  aggregates.
- `ingest` (`IngestService`): resumable checkpointed `backfill_nz` and
  `backfill_heatpump` (`--workers 2`), live `poll_nz_live` (15m cursor overlap)
  and `poll_heatpump` (30m lookback), and daily `reconcile` (refreshes catalogs,
  logs live-vs-CSV parity deltas to `reconciliation_audit`, and compacts rows
  older than the 48h buffer to Parquet).
- `backup` (`BackupService`): compacts finalized SQLite rows, snapshots
  `state.sqlite` safely via `sqlite3.Connection.backup`, writes a SHA-256
  `manifest.json` + `latest.json`, syncs Parquet incrementally to GCS via
  `ObjectStore.rsync`, and records `BackupRecord` in `backup_history`.
  `restore` downloads into a staging directory, verifies every SHA-256 and
  SQLite/DuckDB integrity before atomically swapping the live directory, and
  invokes an optional catch-up hook.
- `analytics` (`AnalyticsService`, `SeriesQuery`, `choose_resolution`):
  read-only DuckDB analytical service over unified Parquet + SQLite views.
  Provides data freshness (`get_health`), entity/hierarchy catalogs
  (`list_entities`), native or downsampled (`auto`/`5m`/`1h`/`1d`) multi-node
  time series with optional covariates (`get_series`), native 5-minute summary
  statistics (`get_stats` for `24h`, `7d`, `30d`, `90d`, `1y`, `selected` with
  `min`, `p05`, `p50`, `mean`, `std`, `p95`, `p99`, `p99.9`, `max`,
  `peak/p50`, `completeness %`, `active_entities`), and diurnal weekday/weekend
  bands + load duration curve + histogram (`get_profile`).
- `web/app` (`create_server`, `ForecastHttpServer`) & `web/static/*`:
  localhost-only (`127.0.0.1:8080`) stdlib `ThreadingHTTPServer` exposing
  `/api/{health,entities,series,stats,profile}` and a zero-build Plotly.js
  explorer with NZ 4-level hierarchy drilldown & multi-node overlay,
  HeatpumpMonitor fleet/per-active-mean/fixed-cohort/system views, covariate
  overlays, toggleable `7d p50`/`p95`/`p99.9` lines, native 5m stats table,
  diurnal & distribution charts, and CC BY 4.0 attribution.
- `cli` (`python3 -m forecast_data.cli`): thin CLI entrypoint:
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
  python3 -m forecast_data.cli --data-dir "$DATA_DIR" serve --host 127.0.0.1 --port 8080
  ```

## Maintainer Guide

### Strict one-way DAG
- `models` → stdlib only
- `boundaries/clock` → stdlib only
- `boundaries/object_store` → stdlib only
- `boundaries/http` → `requests`, `urllib3`
- `sources/nz_emi_common` → `models`
- `sources/{nz_emi_hist,nz_emi_live}` → `sources/nz_emi_common`, `models`, `boundaries/http`
- `sources/heatpump` → `models`, `boundaries/http`
- `state` → `models` (stdlib `sqlite3` only)
- `storage/duckdb_store` → `models`, `duckdb`
- `analytics` → `storage/duckdb_store`, `boundaries/clock`, `models`, `duckdb`
- `web/app` → `analytics`, `models` (stdlib `http.server` only)
- `ingest` → `sources/*`, `storage/duckdb_store`, `state`, `boundaries/clock`, `models`
- `backup` → `storage/duckdb_store`, `state`, `boundaries/{clock,object_store}`, `models`
- `cli` → `ingest`, `backup`, `analytics`, `web/app`, `storage/duckdb_store`, `state`, `sources/*`, `boundaries/{clock,http,object_store}`, `models`

All layers accept minimal boundary protocols so unit tests run with simple
hand-written fakes (`forecast_data/tests/fakes.py`) and zero mocking frameworks.

## Data Attribution (CC BY 4.0)
- **HeatpumpMonitor.org / OpenEnergyMonitor** — licensed under CC BY 4.0.
- **New Zealand Electricity Authority (EMI)** — licensed under CC BY 4.0.
