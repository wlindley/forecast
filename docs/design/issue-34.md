# Issue #34: Electrical Load Explorer Speed, Reliability & Reasonable Defaults

Status: **proposed — awaiting approval**

## 1. Root-Cause Diagnosis

Code inspection of `duckdb_store.py`, `analytics.py`, `web/app.py`, and `web/static/app.js` explains both the extreme latency and why every load fails with `Failed to fetch`:

1. **Silent TCP drops & OOM crashes → `Failed to fetch`**:
   - `ForecastRequestHandler.do_GET()` catches only `ValueError` around `_dispatch_api()`. Any DuckDB error (`OutOfMemoryException`, `IOException`), `sqlite3.OperationalError`, or `NaN` JSON error (in `_send_json()` *outside* the `try` block) propagates out of `do_GET()`. Python's `http.server` drops the TCP connection with no HTTP response, which browser `fetch()` reports as `TypeError: Failed to fetch`.
   - `app.js` fires `/api/series`, `/api/stats`, and `/api/profile` simultaneously against `ThreadingHTTPServer`. Each spawns an independent DuckDB connection (`512 MiB` limit, spilling to `/tmp` under `PrivateTmp=true`) plus a redundant full-dataset `get_health()` scan, spiking memory/tmpfs until DuckDB OOMs, systemd OOM-kills `forecast-data-web.service`, or the IAP SSH tunnel drops the stalled stream.
2. **4× full-dataset `get_health()` scans per page load**:
   - `_resolve_window()` calls `analytics.get_health()` on every `/api/series`, `/api/stats`, and `/api/profile` request (even when `start`/`end` are explicit).
   - `get_health()` executes `SELECT ... FROM v_observations WHERE NOT is_missing GROUP BY source` over all years and all sources (~100–250M+ rows), defeating Parquet footer statistics.
3. **1-year native 5-minute hierarchy window sort in `/api/stats` on every load**:
   - `get_stats()` unconditionally computes `("24h", "7d", "30d", "90d", "1y", "selected")`, scanning 365 days × ~250 nodes (~26M+ rows) even on a `7d` default view.
   - `_hier_obs_cte()` evaluates per-row ICU `AT TIME ZONE 'Pacific/Auckland'` in a non-equi join against `v_entity_hierarchy` and runs `QUALIFY row_number() OVER (PARTITION BY timestamp_utc, entity_id ...)` over all 26M+ rows, scans `WITH base` 6× in `UNION ALL`, and applies `group_key IN (...)` *after* the window.
4. **No Parquet partition pruning + eager full-store covariate schema validation**:
   - Every `open_query_connection()` runs `DESCRIBE SELECT * FROM read_parquet(...)` on *every* covariate Parquet file across all sources/years (~120–150 files) even when `v_covariates` is never queried (`/api/health`, `/api/entities`, `/api/stats`, `/api/profile`, `/api/series` without covariate).
   - `v_observations` opens all monthly Parquet partitions across all sources/years instead of only the 1–2 months overlapping `[start_utc, end_utc)`.
   - `list_entities()` opens a full DuckDB connection even though it reads only `state.sqlite`.
5. **All-or-nothing UI loading**:
   - `Promise.all([series, stats, profile])` blocks all charts if `/api/stats` fails; rapid clicks do not cancel stale requests; `resp.json()` throws `SyntaxError` on non-JSON error responses.

## 2. Proposed Design & Reasonable Defaults

| Setting / Choice | Recommendation | Why |
|---|---|---|
| **Default source** | First source with data (`observation_count > 0`), else registry order (`nz_emi`) | Prevents landing on an empty screen when only one source is populated |
| **Default range & resolution** | **`7d`** preset with **`auto`** (`5m`, 2,016 pts) | Shows full weekday/weekend diurnal pattern, matches 7d overlays, touches only 1–2 monthly Parquet files (<200ms) |
| **Default stats windows** | **`24h`, `7d`, `selected`** on initial load; on-demand **"Load 30d / 90d / 1y"** button (`?windows=all`) | Drives the 7d reference lines and selected summary in <200ms without scanning 365 days on every click |
| **Default entity selection** | Sort active entities (`last_seen_utc` descending) first when picker opens | Avoids auto-selecting a decommissioned/empty node |
| **Web server resource bounds** | `serve` defaults: `memory_limit_mb=256`, `threads=2`, `max_concurrent_queries=2`, spill dir `<data_dir>/.duckdb_tmp` | Keeps peak DuckDB RAM <= ~512 MiB on small VMs and avoids filling `/tmp` tmpfs under `PrivateTmp=true` |
| **Panel loading** | Load `/api/series` independently from `/api/stats` and `/api/profile` with `AbortController` | Time-series chart appears immediately; a slow/failing secondary panel never hides primary data |

## 3. Architecture & Module DAG

Zero new dependencies and zero new DAG edges — preserves the strict one-way DAG:

```mermaid
flowchart TD
  CLI["cli.py (serve flags: memory/threads/concurrency)"] --> WEB["web/app.py (500 JSON boundary, NaN sanitizer, ?windows=)"]
  WEB --> ANA["analytics.py (disjoint hierarchy spans, cached health, semaphore, single-pass stats)"]
  ANA --> STORE["storage/duckdb_store.py (partition pruning, schema cache, footer freshness, SQLite catalog, data-disk spill)"]
  ANA --> CLK["boundaries/clock.py"]
  STORE --> MOD["models.py"]
  ANA --> MOD
  WEB --> MOD
```

## 4. Module Interfaces & Key Changes

### `forecast_data/storage/duckdb_store.py`
- **Scoped `open_query_connection`**: add backwards-compatible keyword args `(*, source: str | None = None, start_utc: int | None = None, end_utc: int | None = None, include_covariates: bool = True)`. Prune Parquet files and `live_ranges` to matching `(source, year, month)` partitions overlapping `[start_utc, end_utc)`; when `include_covariates=False`, skip covariate glob/verification and bind `v_covariates` to `_EMPTY_COV_SQL`.
- **Cached covariate schema verification**: cache verified Parquet paths keyed by `(path, mtime_ns, size)` so unchanged monthly files are `DESCRIBE`d once.
- **Data-disk spill dir**: use `<data_dir>/.duckdb_tmp` when `data_dir` exists and is writable (falling back to `tempfile.gettempdir()`), keeping large spills off small `/tmp` tmpfs.
- **Fast freshness helper (`inspect_source_freshness`)**: compute per-source `(earliest_utc, latest_utc, observation_count, entity_count)` via:
  1. Direct SQLite `entities` count + `live_observations` bounds/counts.
  2. Parquet footer `parquet_metadata(...)` (`SUM(row_group_num_rows - stats_null_count)` on `load_kw`, falling back to column scan only if `stats_null_count IS NULL`) for clean non-overlapping months.
  3. Boundary-month scan (oldest/newest non-empty month only) for exact `earliest_utc` / `latest_utc`, plus exact deduped scan *only* for any month overlapping SQLite `live_observations`.
- **Direct SQLite dimension reader (`read_entities`, `read_entity_hierarchy`)**: read `entities` and `entity_hierarchy` directly from `state.sqlite` without spinning up DuckDB or touching Parquet.

### `forecast_data/analytics.py`
- **Pre-resolved disjoint hierarchy intervals (`resolve_hierarchy_intervals`)**: pure helper converting ~250–500 effective-dated `HierarchyEntry` rows in `ZoneInfo(tz)` to clipped UTC half-open `[eff_start_utc, eff_end_utc)` spans, resolving `(start_date DESC, group_key ASC)` precedence into guaranteed-disjoint spans, and filtering `keys` *before* DuckDB.
- **Zero-`QUALIFY`, zero-per-row-`AT TIME ZONE` SQL**: insert the tiny disjoint spans into temp table `_hier_map`. Use pure hash equi-join `o.entity_id = h.entity_id` when spans cover the full window (fast path) or integer range join otherwise; push `o.entity_id IN (...)` when keyed so Parquet skips irrelevant row groups; replace `COUNT(DISTINCT entity_id)` with exact `COUNT(*) FILTER (WHERE NOT is_missing)` (unique `(source, entity_id, timestamp_utc)` + disjoint `_hier_map`).
- **Fingerprint-cached `get_health()` & `get_source_bounds(source)`**: validate cache against `stat()` `(mtime_ns, size)` of observation Parquet files + `state.sqlite`/`-wal` (<1ms warm, <100ms cold).
- **Single-pass `get_stats()` with window presets**: materialize `base` ONCE into temp table `_stats_base`; default `DEFAULT_STATS_WINDOWS = (("24h", 86400), ("7d", 7 * 86400))` + `"selected"`, with `EXTENDED_STATS_WINDOWS` (`24h, 7d, 30d, 90d, 1y`) available via `windows=...`.
- **Bounded concurrency**: optional `max_concurrent_queries: int | None = None` (`threading.Semaphore`) on `AnalyticsService` guarding DuckDB query execution.

### `forecast_data/web/app.py` & `forecast_data/cli.py`
- **Resilient JSON error boundary**: wrap `_dispatch_api()` + `_send_json()` so `ValueError` → HTTP 400 JSON, any other `Exception` → log traceback + HTTP 500 JSON `{"error": ...}`; sanitize non-finite floats (`NaN`/`Inf` → `None`); ignore `BrokenPipeError`/`ConnectionResetError` on client abort.
- **Window resolution without redundant health scans**: skip `get_health()` when both `start` and `end` are explicit; otherwise use cached `analytics.get_source_bounds(source_id)`.
- **`/api/stats?windows=...`**: accept `default` (default), `all`, or comma-separated window names (`24h,7d,30d,90d,1y`).
- **`cli.py serve`**: add `--memory-limit-mb` (default `256`), `--threads` (default `2`), `--max-concurrent-queries` (default `2`).

### `forecast_data/web/static/{index.html,app.js,charts.js}`
- Parallelize `/api/sources` + `/api/health` on startup; auto-select first source with data; pass explicit resolved `start`/`end` to `/api/{series,stats,profile}` so all three share one exact window.
- Load `/api/series`, `/api/stats`, `/api/profile` independently (no `Promise.all` all-or-nothing failure); render series immediately and apply 7d reference lines once `/api/stats` completes; abort superseded fetches with `AbortController`; handle non-JSON HTTP errors cleanly.
- Add **"Load 30d / 90d / 1y"** button in the Stats card, show a clear empty-state message when a window has no data, and sort active entities first in the entity picker.

## 5. Boundary Test Plan (Red-Green-Refactor TDD, Hand-Written Fakes Only)

| Module | Key Boundary Test Cases |
|---|---|
| `duckdb_store.py` | Scoped `open_query_connection` prunes Parquet files to overlapping UTC months & skips covariate files when `include_covariates=False`; schema cache invalidates on modified file; `inspect_source_freshness` matches exact non-missing counts/bounds across clean Parquet, all-missing months, and SQLite live overlap; direct SQLite entity/hierarchy reads; data-disk temp spill dir creation |
| `analytics.py` | `resolve_hierarchy_intervals` covers `Pacific/Auckland` DST transition days, overlapping `start_date`/`group_key` precedence, mid-window reassignment, `include_in_parent_rollup=False`, and pre-filtered `keys`; `EXPLAIN` confirms zero `WINDOW` operator on hierarchy queries; `get_health()` cache hit & invalidation on writes; `get_stats()` default vs extended windows; semaphore validation |
| `web/app.py` & `cli.py` | Unhandled backend exception returns HTTP 500 JSON (never drops connection); `NaN`/`Inf` floats serialize safely as `null`; explicit `start`/`end` skips health inspection; `/api/stats?windows=all` vs default; `cli serve` wires bounded memory/threads/concurrency flags |

## 6. Incremental Delivery Plan (≤ 200 LOC / Commit)

1. `duckdb_store.py` + `test_duckdb_store.py`: scoped connections, schema cache, footer-based freshness, direct SQLite dimension reads, data-disk temp spill.
2. `analytics.py` + `test_analytics.py`: disjoint hierarchy interval resolution, zero-`QUALIFY` queries, cached health/bounds, single-pass default/extended stats, concurrency semaphore.
3. `web/app.py` + `cli.py` + `test_web.py` + `test_cli.py`: JSON 500 error boundary, NaN sanitizer, fast window resolution, `?windows=`, bounded `serve` defaults.
4. `web/static/{index.html,app.js,charts.js}` + `forecast_data/README.md`: progressive independent UI loading, `AbortController`, smart defaults, extended-stats button, empty-state messaging, docs update.
