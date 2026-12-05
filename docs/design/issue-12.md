# Issue #12: Electrical Load Data Pipeline, Backup/Restore & Exploration Webpage

Status: **rev 1 (proposed, awaiting owner approval)**

## 1. Goals & Verified Findings

Build a repeatable, idempotent ingestion pipeline, local database with backup/restore, and interactive web explorer on `agents-vm` for two free **CC BY 4.0** 5-minute (`300s` UTC) electrical load datasets:

1. **HeatpumpMonitor.org (OpenEnergyMonitor / Emoncms)**: ~883 cataloged systems (~700 live), 10s native telemetry downsampled to 5m UTC (`heatpump_elec`, `immersion_elec`, `heatpump_heat`, `heatpump_outsideT`, `heatpump_roomT`).
2. **New Zealand Electricity Authority (EMI) 5-Min RTD GXP Load**: 213 active POCs (~172 load GXPs) across 4 levels (`GXP → 41 Regions / 90 Utilities → 2 Islands → NZ Total`), from `2020-09-10` to live.

### Facts verified against live sources & `agents-vm`
| Check | Verified Finding | Design Consequence |
|---|---|---|
| `agents-vm` host | `e2-medium` (2 vCPU, 3.8 GiB RAM, 30 GB disk / 24 GB free), shared with `forecast-agent`; IAP SSH only; `gcloud` installed | Low RAM + high compression required; web UI binds `127.0.0.1:8080` (via IAP tunnel); run under isolated non-sudo `forecast-data` user |
| Scale (6+ yrs, 5m) | NZ EMI ~135M rows + HPM ~185M rows ≈ **~300M+ rows total** | Row-store SQLite (~15–25 GB) would crowd disk & run slow quantiles; columnar Parquet + DuckDB compresses to **~2–5 GB** and computes exact quantiles in ms |
| HPM alignment | `/timeseries/data?interval=300&average=1` anchors buckets to `start` (unaligned `start` returned `ts % 300 == 297`) | Always floor/ceil `start` and `end` to multiples of `300` UTC before requesting |
| HPM rate limits | 883 systems, no bulk endpoint; high concurrency causes 24–56% timeouts | Cap concurrency to 1–2 workers, 30d chunks, exponential backoff, resumable checkpoints; default live poll every 15m (~2–3m sweep) |
| NZ multi-unit POCs | ~10,500 `(interval, POC)` pairs/day have >1 row (e.g., `ARI1102`, `BPE0331`, `GLN0332` emit generator rows with `LoadMegawatts=0.0` + `UnitCode=N/A` carrying load) | Sum `LoadMegawatts` and `GenerationMegawatts` per `(timestamp_utc, poc)` instead of last-row-wins overwrite |
| NZ schema & DST | `2021-06-01` and `2026-12-04` CSVs share the same 17 columns; `IntervalDateTime` has explicit `+12:00`/`+13:00` offsets; negative loads occur (e.g. `-3.8 MW` net injection) | `fromisoformat()` handles CSV DST cleanly; preserve signed `load_kw`; disambiguate live JSON fall-back DST via UTC `RunDateTime` |
| NZ hierarchy | `NetworkSupplyPointsTable` (~450 KB) has `Start date`/`End date`, `Reconciliation type` (`GN`/`EN`), and `Embedded under POC code` | Join on effective dates and exclude `EN` embedded nodes from parent rollups to prevent double-counting |

## 2. Architecture & Storage

```mermaid
flowchart LR
  HPM["HeatpumpMonitor.org"] --> ING["Ingester (systemd timers)"]
  NZH["NZ EMI CSVs + NSP"] --> ING
  NZL["NZ EMI Live RTD (API key)"] --> ING
  ING --> SQL[("state.sqlite WAL: checkpoints + 48h buffer + dims")]
  ING -->|atomic temp+rename| PQ[("Hive Parquet zstd: source/year/month")]
  PQ --> WEB["Web Explorer (127.0.0.1:8080, DuckDB)"]
  SQL --> WEB
  BKP["Backup / Restore CLI"] <-->|daily rsync + SHA-256 manifest| GCS[("gs://<project>-forecast-data")]
  BKP --> PQ
  BKP --> SQL
  YOU["Laptop via IAP SSH -L 8080"] <--> WEB
```

**Why DuckDB + Partitioned Parquet + SQLite WAL?**
- **Zero lock contention**: SQLite WAL handles concurrent writes (pollers) and reads (web UI) for the rolling 48h live buffer & checkpoints; historical monthly Parquet files are written atomically (`tmp` + `os.replace`).
- **Fast native quantiles**: Web explorer opens an in-memory DuckDB connection over a unified view (`v_observations`) merging Parquet + SQLite (`reconciled` overrides `live`) and runs vectorized `quantile_cont` in ms.
- **Small disk & cheap incremental backup**: ~2–5 GB total; past months are immutable so daily GCS backups upload only changed partitions + `state.sqlite` (~MBs/day; ~$0.15/mo). Restore finishes in ~1–2 min vs hours for a cold HPM crawl, while full upstream backfill remains 100% repeatable.

### Canonical Schema (`$FORECAST_DATA_DIR`, default `/var/lib/forecast-data`)
- `parquet/observations/source=<nz_emi|heatpump>/year=<YYYY>/month=<MM>/part.parquet`
- `parquet/covariates/source=<nz_emi|heatpump>/year=<YYYY>/month=<MM>/part.parquet`
- `state.sqlite` (WAL): `live_observations`, `live_covariates`, `entities`, `nz_hierarchy`, `checkpoints`, `reconciliation_audit`, `ingest_runs`, `backup_history`.
- **Observations**: `(timestamp_utc INT64 [% 300 == 0], source TEXT, entity_id TEXT, load_kw DOUBLE nullable, is_missing BOOL, quality TEXT ['live'|'reconciled'])`. Units: NZ `MW * 1000`, HPM `heatpump_elec W / 1000` (signed values preserved).
- **Covariates**: NZ (`generation_kw`, `price_nzd_per_mwh`, `is_dead`, `is_disconnected`); HPM (`immersion_kw`, `heat_kw`, `outside_temp_c`, `room_temp_c`).

## 3. Ingestion, Reconciliation, Backup & Webpage

- **`backfill`**: Idempotent & resumable per NZ trading day (marking skipped RTD runs `< 288/day` as `is_missing=True`) and per `(system_id, YYYY-MM)` HPM 30d chunk (`--workers 2`, exponential backoff).
- **`poll`**: NZ live RTD every **5m** (`last_cursor - 15m` overlap, `Ocp-Apim-Subscription-Key`); HPM active systems every **15m** (last 30m window, configurable).
- **`reconcile` (daily)**: Refreshes `NetworkSupplyPointsTable` & `public.json`; replaces reconciled NZ trading days with historical CSVs, logs parity deltas (`max_abs_diff_kw`, `missing_live_slots`) to `reconciliation_audit`, and compacts finalized months to Parquet.
- **`backup` / `restore`**: `backup` compacts finalized rows, runs `sqlite3.Connection.backup`, writes `manifest.json` with SHA-256 checksums for every file, and syncs to GCS via `gcloud storage rsync`. `restore [--snapshot latest|<id>] [--catch-up]` downloads into staging, verifies every SHA-256 before atomic swap, runs `verify`, and optionally catches up to `now()`.
- **Web Explorer (`127.0.0.1:8080`, Python `ThreadingHTTPServer` + static HTML/JS + Plotly.js, no Node build)**:
  - **Controls**: Source switcher; NZ 4-level hierarchy drilldown & multi-node overlay (`NZ Total → Island → Region/Utility → GXP`); HPM `Fleet Total`, `Per-Active-Site Mean`, `Fixed Cohort` (e.g. pre-2024/2025), or individual system + covariate overlay; range presets (`24h`, `7d`, `30d`, `90d`, `1y`, `All`, custom) + display resolution (`Auto`/`5m`/`1h`/`1d`); toggleable `7d p50`/`p95`/`p99.9` overlays.
  - **Stats panel** (always computed on native 5m observations, excluding `is_missing` from quantiles while counting them in completeness): trailing `24h`, `7d`, `30d`, `90d`, `1y`, and `Selected` rows × `min, p05, p50, mean, std, p95, p99, p99.9, max, peak/p50, completeness %, active entities`.
  - **Extra views**: Diurnal hour-of-day `p05/p50/p95` bands (weekday vs weekend), load duration / histogram, data-freshness header, and **CC BY 4.0** attribution footer.

## 4. Module DAG, Interfaces & Boundary Tests

Strict one-way DAG under `forecast_data/` (plus `infra/forecast-data/`):
`cli → {ingest, backup, web/app}` · `ingest → {sources/*, storage/duckdb_store, state}` · `web/app → analytics → storage/duckdb_store` · `backup → {boundaries/object_store, storage/duckdb_store, state}` · `sources/* → {boundaries/http → boundaries/clock, models}` · `{storage, analytics, state} → models`.

| Module | Responsibility & Public Interface | Boundary Test Cases (hand-written fakes only, no mocks) |
|---|---|---|
| `models.py` | Frozen domain types, 5m UTC invariants, unit conversions (`align_5m_floor/ceil`, `mw_to_kw`, `w_to_kw`, `utc_grid_5m`) | Rejects unaligned/naive timestamps; exact conversions; preserves negative load; grid generation |
| `boundaries/{clock,http,object_store}.py` | `Clock`, `HttpClient` (`UrllibHttpClient` + `RetryPolicy`), `ObjectStore` (`GcsCliObjectStore`) | Retries 429/5xx/timeout with fake `Clock`; no retry on 400/401/404; forwards API key header |
| `sources/nz_emi_hist.py` | `parse_dispatch_csv`, `parse_nsp_csv`, `NzEmiHistoricalClient` | Filters `RTD`; sums multi-unit POCs (`ARI1102`); parses `+12:00`/`+13:00` DST (276/300 slots); negative load; skipped slots → `is_missing`; NSP effective dates & `EN` flags |
| `sources/nz_emi_live.py` | `parse_rtd_json`, `NzEmiLiveClient` | Disambiguates fall-back DST via `RunDateTime`; OData `$top`/`$skip` pagination; clear 401 error |
| `sources/heatpump.py` | `parse_catalog`, `parse_available_feeds`, `parse_timeseries`, `HeatpumpClient` | Aligns `[start, end]` to 300s; 30d chunking; skips invalid systems; W→kW; `null` → `is_missing`; covariates |
| `state.py` & `storage/duckdb_store.py` | `StateDb` (WAL checkpoints/dims/live buffer), `DuckDbParquetStore` (compaction + unified DuckDB view) | Idempotent upserts; `reconciled` wins over `live`; atomic Parquet compaction; merged view; NZ 4-level sums exclude `EN` nodes; HPM active count & fixed cohort |
| `analytics.py` | `AnalyticsService` (`get_series`, `get_stats`, `get_profile`, `list_entities`) | Exact `p05/p50/p95/p99/p99.9`, `mean/std`, `completeness %` with missing slots; auto-resolution cutoffs; diurnal bins |
| `ingest.py` | `IngestService` (resumable backfill, poll, reconcile) | Skips completed checkpoints; resumes cleanly after mid-run fake HTTP failure; NZ reconciliation audit delta |
| `backup.py` | `BackupService` (`backup`, `restore`) | Writes SHA-256 manifest; syncs via fake `ObjectStore`; rejects corrupted checksum before swapping live dir; catch-up hook |
| `web/app.py` & `cli.py` | `create_server` (`127.0.0.1` default), `main(argv)` | 200 JSON on `/api/{health,entities,series,stats,profile}`; 400 on bad params; CLI subcommand dispatch |
| `infra/forecast-data/` | Idempotent `setup.sh`, systemd timers/services, README | `bash -n`, `shellcheck -x`, root/arg validation, systemd unit checks |

## 5. Delivery Plan (Small PRs, Commits ≤ 200 LOC)

1. **PR 1**: `models.py`, `boundaries/*`, `requirements.txt` (`duckdb`), tests & module docs. *(Owner adds `forecast_data` to `.github/workflows/tests.yml`.)*
2. **PR 2**: `sources/{nz_emi_hist,nz_emi_live,heatpump}.py` + realistic fixture tests.
3. **PR 3**: `state.py`, `storage/duckdb_store.py`, `ingest.py`, `cli.py` (backfill/poll/reconcile).
4. **PR 4**: `backup.py` + `infra/forecast-data/` (setup script, systemd timers/services, tests).
5. **PR 5**: `analytics.py`, `web/app.py`, `web/static/*`, `serve` command & tests.

## 6. Owner Actions (`wlindley`)

1. **Now (manual approval lag, NZ business hours)**: Request free **NZ EMI Live API key** at https://emi.developer.azure-api.net/signup → **Products** → **`Wholesale market prices`** → submit request (e.g. `forecast-rtd`). Save Primary key once approved. *(Historical NZ CSVs and HeatpumpMonitor need no setup.)*
2. **Before backup rollout (laptop)**: Create private GCS bucket `gs://<project>-forecast-data` (`us-west1`, uniform access) and grant `agents-vm@<project>.iam.gserviceaccount.com` `roles/storage.objectAdmin` **on that bucket only**.
3. **After PR 1 (CI)**: Add `pip install -r requirements.txt` + `forecast_data/tests` & `infra/forecast-data/tests` to `.github/workflows/tests.yml` (agent cannot edit workflows).
4. **After PR 4/5 (VM over IAP SSH)**: `git pull && sudo bash infra/forecast-data/setup.sh gs://<bucket>`, add `NZ_EMI_API_KEY=...` to `/etc/forecast-data/env` (mode 600), and browse via `gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap -- -L 8080:127.0.0.1:8080` → `http://localhost:8080`.

## 7. Open Questions (Recommended Answers in **Bold**)

1. **Storage engine**: **DuckDB + Hive-partitioned Parquet (zstd) + SQLite WAL** vs PostgreSQL/TimescaleDB vs pure SQLite? **DuckDB + Parquet + SQLite WAL** (2–5 GB for ~300M rows, ms percentiles, zero writer/reader lock contention, incremental GCS backup).
2. **Backup & restore**: **Both repeatable upstream backfill AND daily incremental GCS backup/restore (~$0.15/mo)** vs upstream-only re-download? **Both** (~1–2 min restore vs hours to politely re-crawl HPM).
3. **VM isolation**: **Reuse `agents-vm` with a dedicated non-sudo `forecast-data` user** vs a second VM (~$25/mo, exceeds $40/mo budget)? **Reuse `agents-vm` with `forecast-data` user.**
4. **Webpage access**: **Bind `127.0.0.1:8080` via IAP SSH tunnel** vs external HTTPS LB (~$18/mo) or Tailscale? **Localhost + IAP tunnel** ($0 cost, zero open ingress).
5. **HPM live cadence & history**: **NZ live every 5m; HPM live every 15m (30m lookback, 2 workers); full backfill to Sep 2020** vs 5m HPM polling or shorter window? **15m HPM poll + full history** (polite to `heatpumpmonitor.org`; configurable via flag).
