# `forecast_data`

Electrical load data ingestion, local DuckDB/Parquet + SQLite WAL storage,
GCS backup/restore, and local exploration server for two 5-minute (`300s` UTC)
datasets (design: [`docs/design/issue-12.md`](../docs/design/issue-12.md)).

## Consumer / User Guide

### Running tests
```bash
python3 -m unittest discover -v -s forecast_data/tests -t .
```
PR 1 modules (`models` and `boundaries`) require only the Python 3.12 standard
library. Storage and analytics modules (PR 3+) also use `duckdb` from
[`requirements.txt`](../requirements.txt).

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
- `Clock` / `SystemClock`: UTC wall time, monotonic clock, and sleep.
- `HttpClient` / `UrllibHttpClient` + `RetryPolicy`: retries transient HTTP
  `429`/`5xx` and transport/timeout errors with capped exponential backoff and
  `Retry-After` support; fails immediately on non-retryable `4xx` without
  leaking request headers.
- `ObjectStore` / `GcsCliObjectStore`: wraps `gcloud storage rsync/cp/ls` with
  `gs://` URI validation and structured `ObjectStoreError` failures.

## Maintainer Guide

### Strict one-way DAG
- `models` → stdlib only
- `boundaries/clock` → stdlib only
- `boundaries/object_store` → stdlib only
- `boundaries/http` → `boundaries/clock`

Higher layers delivered in subsequent PRs (`sources/*`, `state`, `storage`,
`ingest`, `backup`, `analytics`, `web`, `cli`) import downward only and accept
the boundary protocols above so every unit test runs with hand-written fakes
(`forecast_data/tests/fakes.py`) and zero mocking frameworks.

## Data Attribution (CC BY 4.0)
- **HeatpumpMonitor.org / OpenEnergyMonitor** — licensed under CC BY 4.0.
- **New Zealand Electricity Authority (EMI)** — licensed under CC BY 4.0.
