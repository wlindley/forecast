# Issue #67: Active Forecaster Timeline, Objective Function & Status Page

Status: **proposed** (awaiting owner approval on Issue #67)

## 1. Summary & Confirmed Design Decisions

Track a single global active `Forecaster` over time with weekend-only transitions (`America/Los_Angeles`), persist every issued 5-minute forecast durably on `agents-vm`, define and compute the canonical $\tau = 0.999$ asymmetric objective function and coverage diagnostics across the two canonical aggregate load series, and publish a stitched 30-day **Active Forecaster** dashboard (`#active_model`) to the GitHub Pages status site.

| Area | Confirmed Decision | Rationale |
|---|---|---|
| **Objective function** | **Asymmetric Pinball Loss at $\tau = 0.999$** (raw kW, lower is better) plus **Normalized Pinball Loss** (`%` of 30d reference mean actual load) | Unique strictly proper scoring rule whose minimizer achieves `forecast >= actual` 99.9% of the time (999:1 shortfall-to-excess ratio); matches `ForecastRequest.target_quantile = 0.999`; dimensionless `%` makes `heatpump` and `nz_emi` comparable side-by-side. |
| **Co-headline & diagnostics** | **Coverage (`% forecast >= actual`)** co-headline + compact numbers for **Mean Excess** (`kW` & `%`), **Exceedance Count**, **Max Shortfall** (`kW`), and **Abstention Rate** (`%`) | Directly checks the 99.9% SLA and exposes *why* objective scores move without allowing models to game coverage by abstaining. |
| **Missingness & abstentions** | Exclude `actual is None` slots from scoring; count model abstentions (`forecast is None` when `actual` exists) as **misses** in coverage and exclude from kW loss averages while reporting abstention rate separately | Missing upstream telemetry never penalizes a model; abstaining cannot artificially inflate coverage %. |
| **Active forecaster scope & canonical benchmark** | **One global active `Forecaster`** evaluated at `horizon = 3600s` (1h), `target_quantile = 0.999` on two canonical aggregate series: **`heatpump/fleet_total`** (~700 live entities) and **`nz_emi/total` (`key="NZ"`)** (~172 load GXPs); initialized to `persistence` v1 | Clean single global active-model record; `nz_emi/total` is the NZ hierarchy level closest to `heatpump/fleet_total` in leaf-entity count and provides one clean 30-day stitched chart per source. |
| **Timezone & Sat/Sun rule** | **`America/Los_Angeles` (PST/PDT via `zoneinfo`)** for weekend switch validation, chart axes/tooltips, and displayed timestamps; internal storage in aligned 5m UTC epoch seconds | Append-only timeline; every `effective_from_utc` must fall on Saturday or Sunday in Pacific time and cannot be backdated across already-issued forecasts. Stitched by `origin_utc`. |
| **Source of truth (Option B)** | Durable runtime SQLite WAL store (`/var/lib/forecast-data/forecasting.sqlite`) behind `ForecasterScheduleStore` & `ForecastLogStore` ABCs, backed up nightly to GCS alongside `state.sqlite`, published to `status-data` | Enables future automated weekend promotions without committing to protected `main`; full audit trail stays publicly visible on the status page and protected by checksummed GCS backups. |
| **Forecast persistence & backfill** | Persist every issued forecast on `agents-vm` every 5m + automatic leak-free 30-day initial backfill via `DuckDbContextLoader` | Guarantees the exact prediction emitted at `origin_utc` is preserved forever, even if live telemetry is later reconciled or models are retired. |
| **Status page views** | **Option A adaptive chart** (exact 5m points on `24h`; hourly envelope + explicit 5m exceedance markers on `7d`/`30d`; vertical markers at active-forecaster switches). Trailing **1h, 24h, and 30d** average scores & coverage shown as **numbers** in summary cards (not separate score graphs) | Exact 5m scoring with compact static JSON payloads and fast SVG rendering. |

---

## 2. Canonical Objective Function, Timezone & Benchmark Semantics

### 2.1 Canonical Constants (`forecasting/canonical.py`)
- `CANONICAL_TIMEZONE = "America/Los_Angeles"`
- `CANONICAL_HORIZON_SECONDS = 3600` (1 hour)
- `CANONICAL_TARGET_QUANTILE = 0.999`
- `CANONICAL_BENCHMARK_TARGETS`:
  1. `CanonicalSeriesTarget(series=SeriesRef("heatpump", "fleet_total"), label="Heatpump Fleet Total", short_label="Heatpump Fleet")` — `series_id = "heatpump:fleet_total"`
  2. `CanonicalSeriesTarget(series=SeriesRef("nz_emi", "total", key="NZ"), label="NZ National Grid Total", short_label="NZ Grid Total")` — `series_id = "nz_emi:total:NZ"`

### 2.2 Asymmetric Pinball Loss & Window Diagnostics (`forecasting/scoring.py`)
For a single realized 5-minute slot with `actual_kw = y` and `predicted_kw = ŷ` at $\tau = 0.999$:

$$L_{\tau}(\hat{y}, y) = \begin{cases} \tau \cdot (y - \hat{y}) & \text{if } \hat{y} < y \quad (\text{shortfall / exceedance}) \\ (1 - \tau) \cdot (\hat{y} - y) & \text{if } \hat{y} \ge y \quad (\text{excess / over-forecast}) \end{cases}$$

- **Exact 999:1 ratio** at $\tau = 0.999$: a `10 kW` shortfall costs `9.99 kW`; a `10 kW` excess costs `0.01 kW`; an exact hit (`ŷ == y`) costs `0.0` and counts as covered (`ŷ >= y`).
- **Per-slot classification** across a half-open aligned 5-minute window `(start_utc, end_utc]`:
  - `actual_kw is None` → `missing_actual_slots += 1` (excluded from all denominators).
  - `actual_kw is not None` and `predicted_kw is None` (or no issued forecast recorded for that slot) → `abstained_slots += 1`, `scored_slots += 1` (counted as a **miss** in `coverage_pct`, excluded from kW averages).
  - `actual_kw is not None` and `predicted_kw is not None` → `evaluated_slots += 1`, `scored_slots += 1`:
    - `covered = (predicted_kw >= actual_kw)` → `covered_slots += int(covered)`
    - `exceedance = (predicted_kw < actual_kw)` → `exceedance_count += int(exceedance)`
    - `shortfall_kw = max(0.0, actual_kw - predicted_kw)`
    - `excess_kw = max(0.0, predicted_kw - actual_kw)`
    - `pinball_kw = pinball_loss(predicted_kw, actual_kw, quantile=0.999)`
- **Window aggregates** for **`1h`** (`3600s`, 12 slots), **`24h`** (`86400s`, 288 slots), and **`30d`** (`2592000s`, 8,640 slots), anchored to `as_of_utc = align_5m_floor(generated_at)`:
  - `coverage_pct = (covered_slots / scored_slots) * 100.0` (if `scored_slots > 0` else `None`)
  - `abstention_rate_pct = (abstained_slots / scored_slots) * 100.0` (if `scored_slots > 0` else `None`)
  - `mean_pinball_kw = sum(pinball_kw) / evaluated_slots` (if `evaluated_slots > 0` else `None`)
  - `mean_excess_kw = sum(excess_kw) / evaluated_slots` (if `evaluated_slots > 0` else `None`)
  - `max_shortfall_kw = max(shortfall_kw)` (if `evaluated_slots > 0` else `None`)
  - `reference_mean_actual_kw` = mean of non-`None` `actual_kw` over the trailing **30-day** window for that series (stable scale that avoids divide-by-near-zero distortion on quiet 1h nocturnal windows).
  - `normalized_pinball_pct = (mean_pinball_kw / reference_mean_actual_kw) * 100.0` (when both present and reference > 0, else `None`).
  - `mean_excess_pct = (mean_excess_kw / reference_mean_actual_kw) * 100.0` (same guard).

### 2.3 Saturday/Sunday Enforcement (`America/Los_Angeles`) & Stitching
- `is_pacific_weekend(ts_utc)`: converts aligned 5-minute UTC epoch `ts_utc` via `datetime.fromtimestamp(ts_utc, timezone.utc).astimezone(ZoneInfo("America/Los_Angeles"))` and checks `weekday() in (5, 6)` (Saturday or Sunday). Works unambiguously across spring-forward and fall-back DST transitions because stored timestamps are UTC epochs.
- `previous_pacific_saturday_utc(ts_utc)`: walks back to `00:00 America/Los_Angeles` on the most recent Saturday `<= ts_utc` (always an exact 5m UTC boundary) to anchor the initial `persistence@1` bootstrap cleanly on a Pacific weekend.
- **Append-only + no retroactive edits**:
  1. `ForecasterScheduleStore.append(entry)` rejects non-weekend `effective_from_utc` and any `effective_from_utc <= latest_entry.effective_from_utc` with `ScheduleRuleError(ValueError)`.
  2. `ActiveForecasterService.switch(...)` additionally queries `ForecastLogStore.latest_origin_utc()` and rejects any `effective_from_utc <= latest_origin_utc` so switches can never retroactively alter already-issued forecasts (pre-scheduling a *future* Sat/Sun switch is allowed).
- **Stitching**: every `IssuedForecastRecord` is generated for `target_utc = origin_utc + horizon_seconds` using the active entry resolved at `origin_utc` (latest entry with `effective_from_utc <= origin_utc`). Querying `issued_forecasts` by `target_utc` produces the exact stitched 30-day series without replay drift. On the chart (`x = target_utc`), vertical switch markers are placed at `effective_from_utc + horizon_seconds` (the first target slot produced by the new forecaster), with tooltips showing both the origin switch time and first target slot in `America/Los_Angeles`.

---

## 3. Architecture, Security Boundaries & Strict One-Way Module DAGs

### 3.1 Respecting `quality/contract/layers.json` & Security Isolation
- **Zero edits to `quality/contract/layers.json`** and **zero new entries in `quality/contract/allowlist.json`**.
- **Public facade cleanup (`forecast_data/__init__.py`)**: export the shared primitives (`INTERVAL_SECONDS`, `RollupAgg`, `SourceSpec`, `align_5m_floor`, `to_epoch_utc`, `validate_5m_timestamp`, `validate_identifier`, `validate_source_id`, `DuckDbParquetStore`, `ResolvedHierarchySpan`, `hier_join_clauses`, `query_cohort_size`, `default_source_specs`) from `forecast_data/__init__.py` (`__all__`). All new and existing `forecasting/` modules import from `forecast_data`, removing all **7** pre-existing `deep_import:forecasting/*` entries from `quality/contract/allowlist.json`!
- **`forecasting/` never imports `status_page/`**: `forecasting/snapshot.py` emits schema-v1 `SectionSnapshot`-compatible JSON directly; end-to-end contract tests feed it through `status_page` (`SectionSnapshot.from_dict`, `import-external`, `SiteBuilder`, `validate_bundle`) and `site/` (`parseActiveModelPayload`) so schema drift fails CI immediately.
- **Preserving `agents-vm` least-privilege isolation** (from `docs/design/issue-40.md`):
  - `forecast-data` user owns `/var/lib/forecast-data` (`0750`) and holds **zero GitHub write credentials**. It runs the 5m forecast runner timer (`forecast-data-forecast.timer`), writes `/var/lib/forecast-data/forecasting.sqlite` and `/var/lib/forecast-data/snapshots/active_model/latest.json`, and exposes a bounded read-only loopback endpoint `GET http://127.0.0.1:8080/api/snapshots/<section_id>` on the existing `forecast-data-web.service` (reusable for future `models` and `pipeline_health` snapshots with zero coupling from `forecast_data` to `forecasting`).
  - `forecast-agent` runner NEVER gets filesystem access to `/var/lib/forecast-data` or `/etc/forecast-data/env`. A scheduled GitHub Actions job (`.github/workflows/active-model-snapshot.yml`, `cron: "30 10 * * *"`, 30 min before `status-page.yml`) fetches `http://127.0.0.1:8080/api/snapshots/active_model` via `python3 -m status_page import-external`, merges into `${RUNNER_TEMP}/status-data`, and pushes to `status-data` via `infra/status-page/push_history.sh`.
  - Nightly `forecast-data-backup.timer` (`BackupService`) automatically hot-snapshots `forecasting.sqlite` alongside `state.sqlite` (via `sqlite3.Connection.backup`), checksums it in `manifest.json`, verifies `PRAGMA integrity_check`, and restores it atomically in `restore()` — backward compatible when `forecasting.sqlite` is absent.

### 3.2 End-to-End Runtime & Publishing Data Flow

```mermaid
flowchart LR
  POLL["forecast-data-poll-{nz,heatpump}.timer"] --> DATA[("/var/lib/forecast-data/state.sqlite + parquet/")]
  DATA --> RUNNER["forecast-data-forecast.timer (5m, forecasting.cli run)"]
  RUNNER --> FDB[("/var/lib/forecast-data/forecasting.sqlite (schedule + issued_forecasts)")]
  RUNNER --> SNAPFILE["/var/lib/forecast-data/snapshots/active_model/latest.json"]
  DATA --> BACKUP["forecast-data-backup.timer (daily)"]
  FDB --> BACKUP
  BACKUP --> GCS[("GCS Backup Bucket (SHA-256 manifest)")]
  SNAPFILE --> WEB["forecast-data-web.service (127.0.0.1:8080/api/snapshots/active_model)"]
  WEB --> PUB["active-model-snapshot.yml (forecast-agent, status_page import-external)"]
  PUB --> BRANCH[("status-data orphan branch")]
  BRANCH --> PAGES["status-page.yml (ubuntu-latest, ExternalSnapshotCollector)"]
  PAGES --> SPA["GitHub Pages SPA (#/active_model)"]
```

### 3.3 Internal `forecasting/` Module DAG (Strictly One-Way)

```mermaid
flowchart TD
  MAIN["forecasting/__main__.py"] --> CLI["forecasting/cli.py (thin entrypoint)"]
  CLI --> INIT["forecasting/__init__.py (public facade)"]
  CLI --> FD["forecast_data (public facade)"]
  CLI --> FC["forecast_common"]

  INIT --> SNAP["forecasting/snapshot.py"]
  INIT --> RUN["forecasting/runner.py"]
  INIT --> SCH["forecasting/schedule_store.py"]
  INIT --> FLOG["forecasting/forecast_log.py"]
  INIT --> SCO["forecasting/scoring.py"]
  INIT --> BND["forecasting/boundaries/__init__.py"]
  INIT --> CAN["forecasting/canonical.py"]
  INIT --> REG["forecasting/registry.py"]
  INIT --> ADP["forecasting/data_adapter.py"]
  INIT --> MEM["forecasting/in_memory_loader.py"]
  INIT --> ART["forecasting/artifact_store.py"]
  INIT --> BASE["forecasting/base.py"]
  INIT --> MOD["forecasting/models.py"]

  SNAP --> SCO
  SNAP --> BND
  SNAP --> CAN
  SNAP --> BASE
  SNAP --> MOD
  SNAP --> FC
  SNAP --> FD

  RUN --> BND
  RUN --> CAN
  RUN --> REG
  RUN --> MEM
  RUN --> BASE
  RUN --> MOD
  RUN --> FC
  RUN --> FD

  SCH --> SQL["forecasting/sqlite_schema.py"]
  SCH --> BND
  SCH --> CAN
  SCH --> MOD
  SCH --> FC
  SCH --> FD

  FLOG --> SQL
  FLOG --> BND
  FLOG --> MOD
  FLOG --> FC
  FLOG --> FD

  SCO --> CAN
  SCO --> MOD
  SCO --> FC

  BND --> BSTOR["forecasting/boundaries/stores.py"]
  BSTOR --> CAN
  BSTOR --> MOD
  CAN --> MOD
  CAN --> FD
  CAN --> FC
  SQL --> FD
```

### 3.4 `status_page/` & `site/` Integration DAG

```mermaid
flowchart TD
  SPCLI["status_page/cli.py (+ import-external)"] --> SPEXT["status_page/external_import.py"]
  SPEXT --> SPHTTP["status_page/boundaries/http.py (HttpFetcher ABC + UrllibHttpFetcher)"]
  SPEXT --> SPHIST["status_page/history_store.py"]
  SPEXT --> SPMOD["status_page/models.py"]

  PREG["site/src/pages/registry.ts (+ active_model)"] --> AMP["site/src/pages/ActiveModelPage.tsx"]
  AMP --> CHART["site/src/components/ForecastVsActualChart.tsx"]
  AMP --> SB["site/src/components/StatusBadge.tsx"]
  AMP --> PT["site/src/data/pacificTime.ts"]
  CHART --> PT
  AMP --> VAL["site/src/data/validators.ts -> activeModelValidator.ts"]
  VAL --> TYP["site/src/data/types.ts (+ ActiveModelPayload & sub-types)"]
  CHART --> TYP
```

---

## 4. Module Interfaces, SQLite Schema & Data Contracts

### 4.1 New Domain Types & Boundaries (`forecasting/`)

#### `forecasting/canonical.py`
```python
CANONICAL_TIMEZONE: Final[str] = "America/Los_Angeles"
CANONICAL_HORIZON_SECONDS: Final[int] = 3600
CANONICAL_TARGET_QUANTILE: Final[float] = 0.999
PACIFIC_ZONE: Final[ZoneInfo] = ZoneInfo(CANONICAL_TIMEZONE)

@dataclass(frozen=True)
class CanonicalSeriesTarget:
    series: SeriesRef
    label: str
    short_label: str

    @property
    def series_id(self) -> str:
        return self.series.canonical_id

CANONICAL_BENCHMARK_TARGETS: Final[tuple[CanonicalSeriesTarget, ...]] = (
    CanonicalSeriesTarget(SeriesRef("heatpump", "fleet_total"), "Heatpump Fleet Total", "Heatpump Fleet"),
    CanonicalSeriesTarget(SeriesRef("nz_emi", "total", key="NZ"), "NZ National Grid Total", "NZ Grid Total"),
)

class ScheduleRuleError(ValueError):
    """Raised when a schedule transition violates Pacific Sat/Sun or append-only rules."""

def is_pacific_weekend(ts_utc: int) -> bool: ...
def require_pacific_weekend(ts_utc: int, field_name: str = "effective_from_utc") -> int: ...
def previous_pacific_saturday_utc(ts_utc: int) -> int: ...
def format_pacific_iso(ts_utc: int) -> str: ...
```

#### `forecasting/boundaries/stores.py`
- **`ActiveForecasterEntry`** (frozen dataclass):
  - `effective_from_utc: int` — aligned 5m UTC; validated via `require_pacific_weekend(...)`
  - `forecaster_id: str` — path-safe identifier (e.g. `"persistence@1"`, max 128 chars)
  - `model_name: str` — validated identifier (`validate_identifier`)
  - `model_version: str` — validated version (`_VERSION_RE`)
  - `params: tuple[tuple[str, str | int | float | bool], ...] = ()` — sorted JSON-safe params for `ForecasterRegistry.create(...)`
  - `artifact_id: str | None = None` — optional `ForecasterStore` artifact ID (validates `validate_artifact_id` when present)
  - `recorded_at_utc: int = 0` — non-negative UTC wall-clock epoch
  - `reason: str = ""` — optional trimmed note (max 240 chars)
  - Derived properties: `params_dict`, `effective_from_pacific` (`format_pacific_iso`), `to_dict()`, `from_dict(...)`.
- **`IssuedForecastRecord`** (frozen dataclass, `slots=True`):
  - `series_id: str` (non-empty `SeriesRef.canonical_id`)
  - `origin_utc: int` (aligned 5m UTC)
  - `horizon_seconds: int` (positive 5m multiple)
  - `target_quantile: float` (`0 < q < 1`)
  - `forecaster_id: str`, `model_name: str`, `model_version: str`
  - `predicted_kw: float | None` (finite float or `None` for abstention)
  - `issued_at_utc: int` (non-negative UTC epoch)
  - `is_backfill: bool = False`
  - Derived property: `target_utc -> origin_utc + horizon_seconds`, `abstained -> predicted_kw is None`.
- **`ForecasterScheduleStore(ABC)`**:
  - `list_entries() -> tuple[ActiveForecasterEntry, ...]` (strictly ascending by `effective_from_utc`)
  - `latest() -> ActiveForecasterEntry | None`
  - `active_at(origin_utc: int) -> ActiveForecasterEntry | None` (latest entry with `effective_from_utc <= origin_utc`)
  - `append(entry: ActiveForecasterEntry) -> ActiveForecasterEntry` (enforces `entry.effective_from_utc > latest.effective_from_utc` when non-empty; raises `ScheduleRuleError`)
- **`ForecastLogStore(ABC)`**:
  - `record_many(records: Sequence[IssuedForecastRecord]) -> int` (write-once `INSERT OR IGNORE` keyed by `(series_id, origin_utc, horizon_seconds, target_quantile)`; returns count newly inserted)
  - `existing_origins(series_id: str, start_origin_utc: int, end_origin_utc: int, *, horizon_seconds: int, target_quantile: float) -> frozenset[int]`
  - `read_by_target_range(series_id: str, start_target_utc: int, end_target_utc: int, *, horizon_seconds: int, target_quantile: float) -> tuple[IssuedForecastRecord, ...]` (inclusive bounds, ordered by `target_utc`)
  - `latest_origin_utc(series_id: str | None = None) -> int | None` (used by `ActiveForecasterService.switch` to forbid backdating across issued forecasts)

#### `forecasting/sqlite_schema.py`, `schedule_store.py`, `forecast_log.py`
SQLite WAL schema (`forecasting.sqlite`, `schema_version = 1`):
```sql
CREATE TABLE IF NOT EXISTS forecasting_schema_meta (
    key TEXT NOT NULL PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS active_forecaster_schedule (
    effective_from_utc INTEGER NOT NULL PRIMARY KEY,
    forecaster_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    params_json TEXT NOT NULL,
    artifact_id TEXT,
    recorded_at_utc INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS issued_forecasts (
    series_id TEXT NOT NULL,
    origin_utc INTEGER NOT NULL,
    horizon_seconds INTEGER NOT NULL,
    target_quantile REAL NOT NULL,
    target_utc INTEGER NOT NULL,
    forecaster_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_kw REAL,
    issued_at_utc INTEGER NOT NULL,
    is_backfill INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (series_id, origin_utc, horizon_seconds, target_quantile)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_issued_forecasts_target
    ON issued_forecasts (series_id, horizon_seconds, target_quantile, target_utc);
```
Both `SqliteForecasterScheduleStore` and `SqliteForecastLogStore` share `forecasting.sqlite` safely via WAL mode + `busy_timeout = 30000` + `BEGIN IMMEDIATE` on `append()` (preventing concurrent append races). `InMemoryForecasterScheduleStore` and `InMemoryForecastLogStore` mirror the exact contracts with zero disk I/O.

#### `forecasting/scoring.py`
- `pinball_loss(predicted_kw: float, actual_kw: float, *, quantile: float = CANONICAL_TARGET_QUANTILE) -> float`
- `EvaluatedSlot` (frozen dataclass, `slots=True`): `target_utc`, `origin_utc`, `actual_kw`, `predicted_kw`, `forecaster_id`, `pinball_kw`, `excess_kw`, `shortfall_kw`, `covered`, `abstained`.
- `WindowScoreSummary` (frozen dataclass): `window_key` (`"1h" | "24h" | "30d"`), `window_seconds`, `start_utc`, `end_utc`, `total_slots`, `scored_slots`, `evaluated_slots`, `abstained_slots`, `missing_actual_slots`, `covered_slots`, `exceedance_count`, `coverage_pct`, `abstention_rate_pct`, `mean_pinball_kw`, `normalized_pinball_pct`, `mean_excess_kw`, `mean_excess_pct`, `max_shortfall_kw`, `mean_actual_kw`, `reference_mean_actual_kw`; `.to_dict()`.
- `evaluate_slots(target_timestamps, actuals_by_ts, forecasts_by_target_ts, *, horizon_seconds, quantile) -> tuple[EvaluatedSlot, ...]`
- `summarize_window(slots, *, window_key, window_seconds, end_utc, reference_mean_actual_kw) -> WindowScoreSummary`
- `compute_trailing_windows(slots, *, end_utc) -> dict[str, WindowScoreSummary]` (computes 30d `reference_mean_actual_kw` once, then summarizes `"1h"`, `"24h"`, and `"30d"`).

#### `forecasting/runner.py`
- `ForecasterResolver`: resolves an `ActiveForecasterEntry` to a `Forecaster` instance via `ForecasterStore.load(entry.artifact_id)` (when `artifact_id` is set, verifying `model_name`/`model_version`) or `ForecasterRegistry.create(entry.model_name, entry.params_dict)` (verifying `spec.version == entry.model_version`), with an internal cache keyed by `entry.effective_from_utc`.
- `ActiveForecasterService(schedule_store, forecast_log, context_loader, resolver, clock, targets=CANONICAL_BENCHMARK_TARGETS, horizon_seconds=3600, target_quantile=0.999)`:
  - `ensure_bootstrapped(bootstrap_days: int = 30) -> ActiveForecasterEntry | None`: if schedule is empty, appends initial `persistence@1` effective at `previous_pacific_saturday_utc(align_5m_floor(now) - bootstrap_days * 86400 - horizon_seconds)`.
  - `switch(entry_request) -> ActiveForecasterEntry`: validates model resolvability, Pacific Sat/Sun rule, monotonicity, and `effective_from_utc > latest_origin_utc`.
  - `issue_due_forecasts(lookback_minutes: int = 60, *, is_backfill: bool = False) -> IssueRunSummary`: checks missing `origin_utc` slots in `[latest_origin - lookback, latest_origin]` for each canonical series, issues leak-free predictions, writes via `record_many`.
  - `backfill(days: int = 30, *, bootstrap: bool = True) -> IssueRunSummary`: idempotent leak-free 30-day backfill. **Performance optimization on `e2-medium`**: when all active forecasters in the window have `include_children == False`, loads the contiguous target history (`30d + horizon + max_lookback`) in **one** `ContextLoader.load_context` call per series, wraps it in `InMemoryContextLoader`, and executes all 8,640 point-in-time `load_context(series, origin_utc, spec)` calls strictly clamped to `ts <= origin_utc` in `< 1s` (< 50 MB RAM). Falls back to per-slot `ContextLoader.load_context` if any forecaster requires `include_children=True`.

#### `forecasting/snapshot.py`
- `MAX_EXCEEDANCE_MARKERS = 250` (when total 30d exceedances `<= 250`, ships 100% of 5m exceedances; when `> 250`—e.g. initial uncalibrated `persistence@1` baseline—ships the top 250 by `shortfallKw` descending sorted chronologically, sets `exceedancesTruncated: true` and `totalExceedances30d: N`, while `24h` detail still shows every 5m exceedance and all metrics remain exact 5m!).
- `build_active_model_snapshot(schedule_store, forecast_log, context_loader, clock, *, targets=CANONICAL_BENCHMARK_TARGETS, window_days=30) -> dict[str, Any]`:
  - Loads realized 30-day actuals in **1 bulk query per series** (`load_context(series, as_of_utc, HistorySpec(lookback_seconds=window_days * 86400))`).
  - Loads persisted `IssuedForecastRecord`s by `target_utc` range for each canonical series.
  - Computes exact 5m `1h`, `24h`, and `30d` `WindowScoreSummary` metrics.
  - Builds compact Option A series arrays:
    - `detail24h`: up to 288 5-minute points (`{ tsUtc, actualKw, forecastKw, forecasterId, isExceedance }`).
    - `hourly30d`: up to 720 hourly envelope buckets (`{ bucketStartUtc, actualMinKw, actualMeanKw, actualMaxKw, forecastAtMaxActualKw, forecastMeanKw, forecasterId, exceedanceCount, abstainedCount, slotCount }`).
    - `exceedances30d`: up to 250 explicit 5-minute exceedance events (`{ tsUtc, actualKw, forecastKw, shortfallKw, forecasterId }`).
  - Emits a schema-v1 `SectionSnapshot` JSON dict (`sectionId: "active_model"`, `category: "forecasting"`, `title: "Active Forecaster"`, `freshnessMaxAgeSeconds: 129600` [36h], `status: "ok"` [or `"pending"` if schedule empty], `summary`, `payload`, `history: [daily_compact_history_point]`).
  - `daily_compact_history_point` (`pointId = f"{pacific_date}-active_model"`, ~250B) contains only scalar metrics per series (`coverage30dPct`, `coverage24hPct`, `pinball30dKw`, `pinball30dPct`, `pinball24hKw`, `activeForecasterId`), keeping `status-data`'s `history.jsonl` tiny (< 5 MB/year).

### 4.2 `snapshots/active_model/latest.json` (`SectionSnapshot.payload`) Contract

```json
{
  "schemaVersion": 1,
  "timezone": "America/Los_Angeles",
  "horizonSeconds": 3600,
  "targetQuantile": 0.999,
  "windowDays": 30,
  "asOfUtc": 1796889600,
  "objective": {
    "name": "asymmetric_pinball_loss",
    "quantile": 0.999,
    "shortfallWeight": 0.999,
    "excessWeight": 0.001,
    "ratioLabel": "999:1",
    "unit": "kW",
    "lowerIsBetter": true
  },
  "activeForecaster": {
    "forecasterId": "persistence@1",
    "modelName": "persistence",
    "modelVersion": "1",
    "effectiveFromUtc": 1794124800,
    "effectiveFromPacific": "2026-11-07T00:00:00-08:00",
    "recordedAtUtc": 1796889600,
    "artifactId": null,
    "reason": "Initial canonical baseline"
  },
  "timeline": [
    {
      "forecasterId": "persistence@1",
      "modelName": "persistence",
      "modelVersion": "1",
      "effectiveFromUtc": 1794124800,
      "effectiveFromPacific": "2026-11-07T00:00:00-08:00",
      "recordedAtUtc": 1796889600,
      "artifactId": null,
      "reason": "Initial canonical baseline"
    }
  ],
  "series": [
    {
      "seriesId": "heatpump:fleet_total",
      "source": "heatpump",
      "level": "fleet_total",
      "key": null,
      "label": "Heatpump Fleet Total",
      "shortLabel": "Heatpump Fleet",
      "latestActualUtc": 1796889300,
      "referenceMeanActualKw": 842.5,
      "windows": {
        "1h": {
          "windowKey": "1h", "windowSeconds": 3600,
          "startUtc": 1796886000, "endUtc": 1796889600,
          "totalSlots": 12, "scoredSlots": 11, "evaluatedSlots": 11,
          "abstainedSlots": 0, "missingActualSlots": 1,
          "coveredSlots": 6, "exceedanceCount": 5,
          "coveragePct": 54.55, "abstentionRatePct": 0.0,
          "meanPinballKw": 4.12, "normalizedPinballPct": 0.489,
          "meanExcessKw": 8.4, "meanExcessPct": 0.997,
          "maxShortfallKw": 18.2, "meanActualKw": 860.1
        },
        "24h": { "...": "..." },
        "30d": { "...": "..." }
      },
      "detail24h": [
        { "tsUtc": 1796803500, "actualKw": 812.4, "forecastKw": 815.1, "forecasterId": "persistence@1", "isExceedance": false }
      ],
      "hourly30d": [
        {
          "bucketStartUtc": 1794297600,
          "actualMinKw": 790.2, "actualMeanKw": 825.4, "actualMaxKw": 858.0,
          "forecastAtMaxActualKw": 842.1, "forecastMeanKw": 824.0,
          "forecasterId": "persistence@1",
          "exceedanceCount": 4, "abstainedCount": 0, "slotCount": 12
        }
      ],
      "exceedances30d": [
        { "tsUtc": 1796888100, "actualKw": 890.5, "forecastKw": 872.3, "shortfallKw": 18.2, "forecasterId": "persistence@1" }
      ],
      "totalExceedances30d": 4120,
      "exceedancesTruncated": true
    }
  ]
}
```

### 4.3 CLIs, HTTP Endpoint & Deploy/Backup Extensions

1. **`forecasting` CLI (`python3 -m forecasting ...`)**:
   - `status [--data-dir /var/lib/forecast-data] [--json]`
   - `switch --model <name> [--version <ver>] [--forecaster-id <id>] [--params-json '{}'] [--artifact-id <id>] --effective-from <iso-with-offset|now> [--reason <text>] [--data-dir ...]`
   - `backfill [--days 30] [--bootstrap] [--data-dir ...]`
   - `run [--bootstrap-days 30] [--lookback-minutes 60] [--snapshot-out <path>] [--data-dir ...]`
   - `snapshot [--days 30] [--out <path>] [--data-dir ...]`
2. **`forecast_data/web/app.py`**:
   - Accept optional `snapshots_dir: pathlib.Path | None = None` on `create_server` / `ForecastHttpServer` (wired in `forecast_data/cli.py serve` to `data_dir / "snapshots"`).
   - Add read-only `GET /api/snapshots/<section_id>`: validates slug against `^[a-z0-9][a-z0-9_-]{0,63}$`, checks path containment, enforces 2 MiB size ceiling, parses JSON to verify integrity, returns `200` (`no-store`, `nosniff`), `404` when absent, `400` on invalid slug.
3. **`forecast_data/backup.py`**:
   - Allow optional sibling SQLite database `forecasting.sqlite` in `_validate_manifest_rel_path`, `_build_manifest_entries`, `_stage_snapshot`, `_upload_snapshot`, `_download_and_verify_stage`, and `_swap_into_live_dir`:
     - When `data_dir / "forecasting.sqlite"` exists: online hot-backup via `sqlite3.Connection.backup`, SHA-256 entry in `manifest.json`, uploaded to `<snap_uri>/forecasting.sqlite`.
     - On `restore()`: if present in manifest, downloaded, SHA-256 verified, `PRAGMA integrity_check` verified, and swapped atomically alongside `state.sqlite` (clearing `-wal`/`-shm` sidecars) with full rollback on error.
     - When absent: 100% backward compatible with existing snapshots.
4. **`status_page/cli.py` (`import-external`)**:
   - `python3 -m status_page import-external --section <id> (--url <loopback-url> | --file <path>) --history-dir <dir>`
   - Uses `HttpFetcher(ABC)` (`UrllibHttpFetcher` enforcing loopback hosts `127.0.0.1` / `localhost` / `::1` for `--url`), validates via `SectionSnapshot.from_dict(...)` and checks `snapshot.section_id == section`, writes `latest.json` (with `history=()` on disk to avoid duplicating history), and appends each `HistoryPoint` carried in `snapshot.history` via `FileSystemHistoryStore.append_history(...)`.
5. **`infra/deploy/` & `infra/forecast-data/`**:
   - `infra/deploy/forecast_deploy/deployer.py`: also copy `forecasting/` into staged releases (when present) and include `forecasting` in the pre-activation import smoke test.
   - `infra/deploy/forecast_deploy/unit_validator.py`: extend `_MODULE_RE` from `^forecast_[a-z0-9_]+...` to `^(?:forecast_[a-z0-9_]+|forecasting)(?:\.[a-z0-9_]+)*$`.
   - `infra/forecast-data/setup.sh`: also rsync `forecasting/` into bootstrap release and enable `forecast-data-forecast.timer`.
   - Add `infra/forecast-data/systemd/forecast-data-forecast.service` & `forecast-data-forecast.timer` (`OnCalendar=*:0/5`, `RandomizedDelaySec=20s`, `MemoryMax=512M`, `ExecStart=/opt/forecast-data/current/venv/bin/python -m forecasting.cli run --bootstrap-days 30 --lookback-minutes 60`, all required systemd hardening directives).

---

## 5. Status Page UI (`site/src/pages/ActiveModelPage.tsx`)

Registered in `site/src/pages/registry.ts` for `sectionId: "active_model"` (replacing `SectionPlaceholderPage` while degrading gracefully to a clean pending card when `awaitingFirstSnapshot === true` or on schema mismatch). All colors use `:root` CSS custom properties exclusively (zero raw hex/rgba literals).

1. **Active Forecaster Header Card**:
   - Current `forecasterId`, `modelName` v`modelVersion`, `Active since` (formatted in `America/Los_Angeles`), `Horizon: 1h`, `Target: ≥ 99.9% coverage`, and policy pill `"Switches: Sat/Sun (Pacific)"`.
   - Objective function legend pill (`Pinball τ=0.999 · 999:1 shortfall:excess · lower is better`).
2. **Canonical Series Switcher**:
   - Segmented selector between **Heatpump Fleet Total** (`heatpump:fleet_total`) and **NZ National Grid Total** (`nz_emi:total:NZ`), showing each series' trailing 30d coverage % right on the tab so both series are visible at a glance.
3. **Trailing Window Score Cards (Numbers Only — No Score Graphs)**:
   - Three side-by-side KPI cards for **Trailing 1 Hour**, **Trailing 24 Hours**, and **Trailing 30 Days** (for the selected series):
     - **Coverage (`forecast >= actual`)**: bold percentage + `covered / scored` slots + status tint (`ok` when `>= 99.9%`, `warn` when `>= 99.0%`, `err` when `< 99.0%`).
     - **Objective Score (Pinball $\tau = 0.999$)**: raw kW (e.g. `4.120 kW`) **and** normalized `%` of 30d mean actual load (e.g. `0.489%`).
     - **Compact Diagnostics**: Mean Excess (`kW` & `%`), Exceedances (`N`) + Max Shortfall (`kW`), and Abstention Rate (`%`).
4. **30-Day Forecast vs. Actual Graph (`ForecastVsActualChart.tsx`)**:
   - Zero-dependency accessible SVG chart with window toggles: **`24h`** | **`7d`** | **`30d`** (default **`30d`**).
   - **`24h` view**: exact 5-minute actual curve (solid) vs. stitched active-forecaster prediction curve (dashed accent), plus red markers on every 5-minute exceedance (`actual > forecast`).
   - **`7d` / `30d` view**: hourly min–max actual band + solid hourly peak actual line paired with `forecastAtMaxActualKw` accent line, plus explicit red markers for 5-minute exceedances (`exceedances30d` in window, clearly noting `"showing top 250 of N"` when truncated on uncalibrated baselines).
   - **Forecaster Switch Markers**: vertical dashed lines at `effectiveFromUtc + horizonSeconds` whenever the active forecaster changed within the visible window, labeled with `forecasterId` and Pacific timestamp tooltip.
   - All x-axis labels and `<title>` tooltips formatted in `America/Los_Angeles` via `site/src/data/pacificTime.ts`.
5. **Active Forecaster Timeline & Worst Exceedances Cards**:
   - Reverse-chronological table of all Saturday/Sunday schedule entries (`Effective (PT)`, `Forecaster`, `Model`, `Reason`, `Recorded (PT)`).
   - Compact table of the top 10 worst exceedances in the trailing 30 days for the selected series (`Time (PT)`, `Actual`, `Forecast`, `Shortfall`, `Active Forecaster`).

---

## 6. Boundary Test Plan (Strict Red-Green-Refactor TDD, Hand-Written Fakes Only)

| Module / Area | Key Boundary & Edge-Case Tests |
|---|---|
| `forecasting/canonical.py` | Friday `23:55 PST` rejected; Saturday `00:00 PST` & `00:00 PDT` accepted; Sunday `23:55 PST` accepted; Monday `00:00 PST` rejected; spring-forward (`2026-03-08`) and fall-back (`2026-11-01`) DST Sundays handled unambiguously; `previous_pacific_saturday_utc` always yields a 5m-aligned Pacific Saturday `<= ts` |
| `forecasting/scoring.py` | Exact 999:1 shortfall vs. excess pinball loss ratio; `predicted == actual` gives `0.0` loss and `covered=True`; `actual is None` excluded from denominators; abstentions (`forecast is None`, `actual` present) count as coverage misses and are excluded from kW means while updating `abstention_rate_pct`; normalized pinball `%` uses 30d reference mean actual load (returns `None` when reference load `<= 0` or no scored slots); `1h` / `24h` / `30d` window boundaries |
| `forecasting/schedule_store.py` & `forecast_log.py` | Both `InMemory*` and `Sqlite*` tested against identical contract: weekday rejection, non-monotonic timestamp rejection, `active_at` binary search before/on/between/after transitions, write-once `record_many` (`INSERT OR IGNORE` never overwrites existing forecast), `read_by_target_range`, `latest_origin_utc`, WAL persistence across reopen |
| `forecasting/runner.py` | `switch` rejects backdating across `latest_origin_utc`, allows future Sat/Sun pre-scheduling, rejects unknown model/version/artifact; `issue_due_forecasts` skips already-issued origins and records abstentions; `backfill` produces bit-identical results between fast `InMemoryContextLoader` bulk path and direct per-slot `ContextLoader` (proving zero lookahead leakage), handles switches mid-window (stitching by `origin_utc`) |
| `forecasting/snapshot.py` & `cli.py` | End-to-end snapshot with multi-forecaster switch across 30 days; exact 5m metrics + 24h detail + 30d hourly envelope + truncation flag when exceedances > 250; `status_page.models.SectionSnapshot.from_dict` parses emitted JSON cleanly; CLI `status`, `switch`, `backfill`, `run`, `snapshot` with `FakeClock` and temp dirs |
| `forecast_data/backup.py` & `web/app.py` | Backup/verify/restore WITH `forecasting.sqlite` (checks online backup, SHA-256 tamper detection, `PRAGMA integrity_check`, atomic rollback on failure) and WITHOUT `forecasting.sqlite` (full backward compatibility); `GET /api/snapshots/active_model` returns 200, missing returns 404, traversal/invalid slug returns 400, oversized file rejected |
| `status_page/external_import.py` & `cli.py` | Fake `HttpFetcher` (subclassing `status_page.boundaries.http.HttpFetcher`); rejects non-loopback `--url`, section ID mismatch, corrupt JSON; saves `latest.json` and deduplicates `history.jsonl` |
| `infra/deploy/` & `infra/forecast-data/` | `unit_validator.py` validates live `infra/forecast-data/systemd/` including `forecast-data-forecast.{service,timer}` and rejects disallowed modules; `deployer.py` stages `forecasting/` and smoke-tests import; `bash -n` & `shellcheck -x` on `infra/forecast-data/setup.sh` |
| `site/` (Vitest + `site/tests/test_site.py`) | Strict validator tests (`activeModelValidator.test.ts`), `pacificTime.test.ts` (PST/PDT formatting), `ForecastVsActualChart` & `ActiveModelPage` SSR render tests (pending state, active state, series switch, 24h/7d/30d views, switch markers, truncation notice); live **Python (`forecasting`) → `status_page import-external` → `status_page build` → `site` (`parseActiveModelPayload`)** contract test |
| Repo gates | `mypy`, `quality/tests/test_conformance.py` (0 new violations; 7 `deep_import` allowlist entries removed), `tools/run_tests.py` |

---

## 7. Delivery Plan (4 Focused PRs, Commits ≤ 200 LOC)

1. **PR 1 — `forecasting/` core (canonical config, pinball scoring, schedule ledger & forecast log)**:
   - Public facade exports in `forecast_data/__init__.py` + shrink 7 `deep_import:forecasting/*` entries from `quality/contract/allowlist.json`.
   - `forecasting/{canonical,scoring,sqlite_schema,schedule_store,forecast_log}.py` and `forecasting/boundaries/stores.py` + boundary tests & `mypy`.
2. **PR 2 — `forecasting/` runner, leak-free 30d backfill, `active_model` snapshot builder & CLI**:
   - `forecasting/{runner,snapshot,cli,__main__}.py`, `forecasting/__init__.py`, `forecasting/README.md`, and full boundary + end-to-end tests.
3. **PR 3 — `forecast_data/` backup & loopback snapshot API + `status_page/` importer + `infra/` deploy & systemd**:
   - `forecast_data/{backup.py,web/app.py,cli.py}`, `status_page/{boundaries/http.py,external_import.py,cli.py}`, `infra/deploy/forecast_deploy/{deployer.py,unit_validator.py}`, `infra/forecast-data/{setup.sh,systemd/forecast-data-forecast.{service,timer}}`, `infra/status-page/README.md`, and tests.
4. **PR 4 — `site/` Active Forecaster dashboard UI & Python-to-TS contract test**:
   - `site/src/data/{types.ts,pacificTime.ts,activeModelValidator.ts,validators.ts}`, `site/src/components/ForecastVsActualChart.tsx`, `site/src/pages/{ActiveModelPage.tsx,registry.ts}`, `site/src/styles.css`, Vitest + live Python-to-TS contract tests, and doc updates (`docs/design/issue-67.md` marked implemented).

---

## 8. One-Time Owner Rollout Actions (`wlindley`, after PRs 1–4 merge)

Because `forecast-agent` intentionally cannot edit `.github/workflows/` or modify root-owned `/usr/local/lib/forecast-deploy` on `agents-vm`:

1. **Refresh root deploy helper on `agents-vm` (once)** so `forecast-deploy` stages `forecasting/` and accepts `python -m forecasting.*` units:
   ```bash
   cd ~/forecast && git pull --ff-only && sudo bash infra/deploy/setup.sh
   ```
   *(Then trigger a deploy via `deploy.yml` `workflow_dispatch` or next push; `forecast-data-forecast.timer` automatically bootstraps `persistence@1`, runs the 30-day leak-free backfill, and writes `snapshots/active_model/latest.json` on its first tick—no manual backfill needed!)*
2. **Add `.github/workflows/active-model-snapshot.yml`** (documented in `infra/status-page/README.md`, scheduled daily at `10:30 UTC` on `[self-hosted, forecast-agent]` + `workflow_dispatch`) and optionally add `'forecasting/**'` to `.github/workflows/deploy.yml` `on.push.paths`.
