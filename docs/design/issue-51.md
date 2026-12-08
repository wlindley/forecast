# Issue #51: Repository Cleanup, Shared Core (`forecast_common`), and Refactoring

Status: **proposed — awaiting approval**

## 1. Goals & Audit Summary

A full-repository audit across `forecast_data/`, `forecasting/`, `status_page/`, `site/`, `infra/`, `tools/`, `docs/`, and `.github/workflows/` surfaced four themes:

1. **Duplicated cross-package primitives**: `Clock`/`SystemClock`/`FakeClock`, UTC ISO-8601 helpers, strict input validators, atomic text/directory writes, `RunCommand` subprocess helpers, `mypy` test gates (3 verbatim copies), and `bash -n`/`shellcheck` test harnesses (5 copies, 3 silently passing when `shellcheck` is absent).
2. **Dead code, redundant workflow templates, and superseded APIs**: unused symbols/HTML IDs/CSS vars, unused `die()` shell functions, byte-identical workflow templates whose tests skip the live `.github/workflows/` files, and superseded DuckDB rollup methods with zero production callers.
3. **Intra-package & cross-language duplication plus real bugs**:
   - **CI bug (owner-only fix)**: `.github/workflows/tests.yml:31-38` runs `pip install -r requirements.txt` and `python3 tools/run_tests.py` **twice** in the same job.
   - **SPA bug**: `site/src/state/refreshController.ts:83-84` restores a saved hash route on reload and immediately overwrites `activeSectionId` with the pre-restore `initialSectionId`.
   - **SQL & DuckDB duplication**: `_query_cohort_size`, hierarchy join SQL, Parquet atomic merge-and-copy, and SQLite v2 verification are duplicated across `duckdb_store.py`, `analytics.py`, `backup.py`, `state.py`, and `forecasting/data_adapter.py` (with `data_adapter.py` still using the slower `AT TIME ZONE` + `QUALIFY` pattern that `analytics.py` replaced).
   - **Cross-language duplication**: `infra/status-page/push_history.sh:104-124` embeds an inline Python JSONL merger duplicating `status_page/history_store.py`.
4. **Documentation drift & missing READMEs**: `forecasting/README.md` is missing, root `README.md` is 2 lines, `infra/github/app-setup.md` contradicts `infra/webhook-dispatch/README.md`, `infra/github/README.md` still references manual `tests.yml` edits, and several `docs/design/issue-*.md` headers have stale status lines.

## 2. Deployment & Trust Boundaries (What Can vs. Cannot Share Code)

Not every Python package in this repo can import a top-level shared package at runtime:

| Package / Directory | Runtime Deployment Mechanism | Can import `forecast_common` at runtime? |
|---|---|---|
| `forecast_common/` | New stdlib-only leaf package | Leaf (imports stdlib only) |
| `status_page/` | Repo checkout in GitHub Actions (`python3 -m status_page`) | **Yes** |
| `forecasting/` | Repo checkout (`PYTHONPATH=.`) | **Yes** |
| `tools/` (`issue_agent/`, `run_tests.py`) | Repo checkout (`PYTHONPATH=tools` / repo root) | **Yes** (stdlib-only preserved) |
| `forecast_data/` | Staged by `forecast_deploy` into `/opt/forecast-data/releases/<id>/` | **Yes — after one-time deployer sync** (update `deployer.py`, `setup.sh`, and `.github/workflows/deploy.yml` first) |
| `infra/deploy/forecast_deploy/` | Installed as root-owned immutable trust anchor in `/usr/local/lib/forecast-deploy` (`python3 -I`) | **No (security boundary)** — must stay self-contained so repo code never executes as `root` |
| `infra/budget-guard/` | `gcloud functions deploy --source=infra/budget-guard` | **No (Cloud Build boundary)** — source upload contains only that directory |
| `infra/webhook-dispatch/` | `gcloud functions deploy --source=infra/webhook-dispatch` | **No (Cloud Build boundary)** — source upload contains only that directory |
| All `*/tests/` suites | Executed from repo root via `tools/run_tests.py` | **Yes** — dev/CI test helpers (`forecast_common.testing`) are importable from every suite |

> **Why deploy-safe staging matters:** The live `/usr/local/lib/forecast-deploy` on `agents-vm` currently copies only `forecast_data/` into each release. Importing `forecast_common` from `forecast_data/` before updating `/usr/local/lib/forecast-deploy` would break auto-deploy with `ModuleNotFoundError`. The rollout in §7 avoids any outage by updating the deployer in PR 1, syncing `agents-vm` once, and migrating `forecast_data/` in PR 2.

## 3. Removal & Retention Audit

### Verified Active — Keep (Do NOT Delete)
- **`infra/webhook-dispatch/`**: Active Cloud Run Function handling `pull_request_review` / `pull_request_review_comment` webhooks (`.github/workflows/issue-agent.yml` intentionally omits `pull_request*` triggers to block fork PRs from the self-hosted runner).
- **`forecast_data/sources/nz_emi*.py`**: Clean 4-file DAG (`nz_emi_common`, `nz_emi_hist`, `nz_emi_live`, `nz_emi`), no legacy shims.
- **`forecast_data/web/` vs. `site/`**: Distinct roles — private localhost DuckDB/Plotly explorer on `agents-vm` vs. public static GitHub Pages dashboard.
- **`site/src/pages/SectionPlaceholderPage.tsx`**: Intentional generic fallback for roadmap status sections.
- **`forecasting/registry.py:trainable_specs`**: Symmetric public API property (keep and add unit test coverage).

### Confirmed Removals / Retirements

| Item | Location | Reason |
|---|---|---|
| Legacy alias `STATS_WINDOWS` | `forecast_data/analytics.py:59` | Zero callers in code or tests |
| Unused shell `die()` | `infra/agents-vm/lib.sh:11`, `infra/forecast-data/lib.sh:10` | Zero callers anywhere in repo |
| Unused CSS var `--warn` & 4 unused HTML IDs (`level-wrap`, `series-title`, `stats-meta`, `stats-table`) | `forecast_data/web/static/{styles.css,index.html}` | Zero JS/CSS references |
| Unused TS methods `PageRegistry.has()` & `FakeBrowserEnv.activeTimerCount()` | `site/src/pages/registry.ts:46`, `site/src/testing/fakes.ts:112` | Zero callers |
| Redundant re-exports | `status_page/builder.py:30-35`, `status_page/models.py:21-53` | Production modules import from `status_page.validator` / `status_page.codecs` directly |
| Redundant workflow templates *(Decision Q1)* | `infra/deploy/deploy.yml.template`, `infra/status-page/status-page.yml` | Byte-identical to live `.github/workflows/{deploy,status-page}.yml`; existing tests validate only templates and miss live workflow drift. **Recommended:** delete both templates, point tests at `.github/workflows/*.yml`, and update `enable-pages.sh` to verify `.github/workflows/status-page.yml` exists. |
| Superseded DuckDB rollup APIs *(Decision Q2)* | `forecast_data/storage/duckdb_store.py` (`query_hierarchy_rollup`, `_query_fixed_cohort`, `query_fleet_aggregate`, `_hierarchy_rollup_sql`, `RollupPoint`, `FleetAggregatePoint`) | Zero production callers; superseded by `AnalyticsService` and `DuckDbContextLoader` (~110 LoC of older `AT TIME ZONE` + `QUALIFY` SQL + 1 of 3 duplicate `_query_cohort_size` copies). **Recommended:** remove. |

## 4. Architecture & Strict One-Way Module DAG

### New `forecast_common/` Package (Python 3.12 stdlib-only)

```mermaid
flowchart TD
  subgraph Consumers["Repo Packages (strict one-way arrows down)"]
    FD["forecast_data/"]
    FC["forecasting/"]
    SP["status_page/"]
    TL["tools/ (issue_agent, run_tests)"]
    TS["All */tests/ suites"]
  end

  subgraph Common["forecast_common/ (stdlib-only leaf)"]
    TEST["testing.py (FakeClock, mypy & shellcheck runners)"]
    CLK["clock.py (Clock ABC, SystemClock, UTC ISO helpers)"]
    VAL["validation.py (strict primitives, ZoneInfo, SHA-256, path IDs)"]
    FIL["files.py (atomic_write_text, swap_directory_atomic, sha256_file)"]
    SUB["subprocess_util.py (RunCommand, format_process_error)"]
  end

  TEST --> CLK
  TEST --> SUB
  FD --> CLK
  FD --> VAL
  FD --> FIL
  FD --> SUB
  FC --> VAL
  FC --> FIL
  FC --> FD
  SP --> CLK
  SP --> VAL
  SP --> FIL
  SP --> SUB
  TL --> CLK
  TL --> VAL
  TL --> SUB
  TS --> TEST
```

- **Strict acyclicity:** `forecast_common` imports **only** Python stdlib modules. Inside `forecast_common`, `testing.py` may import `clock.py` and `subprocess_util.py`; `clock.py`, `validation.py`, `files.py`, and `subprocess_util.py` are mutually independent leaves.
- **No third-party dependencies:** `status_page/` and `tools/` remain 100% stdlib-only.

## 5. `forecast_common/` Public Interfaces & Boundary Tests

| Module | Public Interface | Key Boundary Test Cases |
|---|---|---|
| `forecast_common/clock.py` | `Clock(ABC)` (`now_utc() -> datetime`), `SystemClock`, `require_utc(dt, field_name="timestamp") -> datetime`, `format_iso_utc(dt) -> str`, `parse_iso_utc(raw, field_name="timestamp") -> datetime` | `SystemClock.now_utc()` returns tz-aware UTC; `require_utc` rejects naive datetimes and converts non-UTC offsets to UTC; `parse_iso_utc` accepts `Z`, `z`, and `+00:00`/`+13:00` offsets, rejects naive or non-ISO strings; `format_iso_utc` round-trips with `parse_iso_utc` |
| `forecast_common/validation.py` | `require_non_empty_str`, `require_non_neg_int`, `require_pos_int`, `require_finite_float`, `require_timezone`, `validate_sha256_hex`, `validate_path_id(value, field_name, *, max_len=63)` | Rejects `bool` for int/float validators; rejects `0`/`-1` for `require_pos_int`, `-1` for `require_non_neg_int`; rejects `NaN`/`±Inf` for `require_finite_float`; rejects blank/whitespace strings; rejects invalid IANA timezones; rejects uppercase/wrong-length SHA-256; rejects `..`, `/`, `\`, leading `.`, and over-length strings in `validate_path_id` |
| `forecast_common/files.py` | `atomic_write_text(path, content, *, encoding="utf-8", fsync=False)`, `swap_directory_atomic(staging_dir, live_dir, *, backup_prefix=".swap-backup-")`, `sha256_file(path, *, chunk_size=65536)` | `atomic_write_text` creates parents, replaces existing file atomically, leaves no `.tmp` artifact on write error; `swap_directory_atomic` works on first install, replaces existing dir, rolls back original dir if replace fails, and leaves no stray backup dir; `sha256_file` matches known digest across multi-chunk files |
| `forecast_common/subprocess_util.py` | `RunCommand = Callable[..., subprocess.CompletedProcess[str]]`, `format_process_error(proc) -> str` | Prefers stripped `stderr`, falls back to stripped `stdout`, falls back to `exit <returncode>` |
| `forecast_common/testing.py` | `FakeClock(Clock)` (`now_utc`, `advance`, `set`), `MYPY_FLAGS`, `assert_mypy_passes(case, target, *, repo_root=None)`, `assert_bash_syntax_and_shellcheck(case, scripts, *, script_dir=None)` | `FakeClock` rejects naive `start_utc`/`set()` and negative `advance()`; `assert_mypy_passes` fails clearly on non-zero exit (tested with fake runner); `assert_bash_syntax_and_shellcheck` checks `bash -n` and explicitly `skipTest`s if `shellcheck` binary is absent (never silently passes) |

## 6. Cross-Package & Intra-Package Refactoring Plan

### A. Cross-Package Migrations to `forecast_common`
1. **Unify `Clock` / `SystemClock` / `FakeClock`**:
   - Delete `forecast_data/boundaries/clock.py` and `status_page/boundaries/clock.py` (or re-export `Clock, SystemClock` from `forecast_data.boundaries` and `status_page.boundaries` `__init__.py` cleanly? Better: import `Clock, SystemClock` directly from `forecast_common.clock` across `status_page` and `forecast_data`, removing the duplicate `clock.py` files and duplicate `test_clock.py` / `FakeClock` copies).
   - Migrate `tools/issue_agent/dispatch.py` UTC clock usage and `test_dispatch.py` `FakeClock` where clean.
2. **Unify validation, UTC parsing, atomic file/dir helpers, and `RunCommand`**:
   - Replace duplicate `require_utc` / `parse_iso_utc` / `format_iso_utc` across `forecast_data`, `status_page`, `tools/issue_agent`.
   - Replace duplicate int/float/str/tz/SHA-256/path-ID validators across `forecast_data`, `forecasting`, `status_page`, `tools/issue_agent`.
   - Replace duplicate `atomic_write_text` (`status_page/history_store.py`), `swap_directory_atomic` (`forecast_data/backup.py`, `forecasting/artifact_store.py`), and `sha256_file` (`forecast_data/backup.py`).
   - Replace duplicate `RunCommand` alias in `forecast_data/boundaries/object_store.py`, `status_page/boundaries/git.py`, and `tools/run_tests.py`.
3. **Unify `mypy` and `shellcheck` test harnesses + expand `mypy` coverage**:
   - Replace the 3 verbatim `test_typecheck.py` files with 10-line delegates calling `assert_mypy_passes`.
   - Add `mypy` gates for `forecast_common`, `tools/issue_agent`, `tools/run_tests.py`, and `infra/deploy/forecast_deploy`.
   - Replace the 5 `bash -n` / `shellcheck -x` loops in `infra/*/tests/` with `assert_bash_syntax_and_shellcheck` (fixing the 3 silent-pass gaps).

### B. Deep Intra-Package Refactors & Bug Fixes
1. **`forecast_data/` & `forecasting/`**:
   - **Shared DuckDB query primitives** (extract a small focused helper module `forecast_data/storage/query_helpers.py` or methods on `DuckDbParquetStore` imported by both `analytics.py` and `forecasting/data_adapter.py`):
     - Single `query_cohort_size(con, source, cohort_before_utc)` (replaces 3 copies).
     - Single disjoint hierarchy-span resolver + temp-table builder (upgrades `forecasting/data_adapter.py` to the fast `_hier_map` path already proven in `analytics.py`, plus scoped `open_query_connection(...)` calls).
     - Single SQL string-literal escaper (`_sql_quote`).
   - **`forecast_data/storage/duckdb_store.py`**:
     - Deduplicate `_merge_csv_into_parquet` and `_compact_partition_from_sqlite` behind a shared `_merge_into_parquet_atomic` helper.
     - Unify the 3 identical SQLite `(source, year, month)` grouping queries and `_sqlite_scope_params`/`_sqlite_scope_where`.
     - Split `open_query_connection` (37 LoC) and `_build_overlap_branches` (34 LoC) to `< 30 LoC`.
   - **`forecast_data/analytics.py`**:
     - Split `get_series` (34 LoC) and `get_stats` (31 LoC) to `< 30 LoC`; share level-dispatch CTE helper between `_base_5m_cte` and `_covariate_cte`; reuse `_ResolvedQuery.hier_filter_keys` in `_prepare_hier_map`.
     - Remove dead `STATS_WINDOWS`; fix missing blank line before `FLEET_MODES`.
   - **`forecast_data/backup.py`**:
     - Fix `_verify_sqlite` opening two consecutive SQLite connections; reuse `swap_directory_atomic` and `sha256_file`.
   - **`forecast_data/ingest.py`**:
     - Deduplicate `_run_backfill_units` and `_run_backfill_to_sqlite` behind one shared loop helper.
   - **`forecast_data/web/`**:
     - Deduplicate `RANGE_PRESETS` against `analytics.EXTENDED_STATS_WINDOWS`; remove unused CSS var `--warn` and 4 unused HTML IDs; split `charts.js:renderSeries` (52 LoC), `charts.js:renderDistribution` (34 LoC), and `app.js:refreshCharts` (42 LoC) into focused `< 30 LoC` helpers.
   - **`forecasting/`**:
     - Deduplicate ascending timestamp, timezone, aligned-span, and covariate/child validation between `models.py`, `in_memory_loader.py`, and `baselines/persistence.py`; add `trainable_specs` test in `test_registry.py`; add `forecasting/README.md`.
2. **`status_page/` & `infra/status-page/`**:
   - Extract shared `build_error_snapshot(...)` (deduplicating `builder.py` and `collectors/external.py`), shared `merge_history_points(...)` / `sync_history_dir(...)` in `history_store.py`, and shared `_read_json_object(...)` in `codecs.py` (deduplicating `history_store.py` and `validator.py`).
   - Add `python3 -m status_page merge-history --src <dir> --dst <dir>` CLI subcommand and replace the 20-line inline Python JSONL merge script in `infra/status-page/push_history.sh:104-124` with a single CLI call.
   - Remove redundant re-exports in `builder.py` and `models.py`; export `GitReader` / `SubprocessGitReader` in `status_page/boundaries/__init__.py`.
   - Extract shared git repo test fixture helper in `infra/status-page/tests/` (removing 3x copy-paste) and split the 57-LoC integration test.
3. **`site/` TypeScript SPA**:
   - **Bug fix**: In `site/src/state/refreshController.ts:81-84`, resolve the restored hash route *after* `navStore.consumeIfFresh(...)` (using `parseHashRoute`) before setting `activeSectionId`, so reload restoration actually fetches and displays the restored section. Add a regression test in `refreshController.test.ts`.
   - Export canonical `SECTION_ID_SOURCE` / `SECTION_ID_RE` from `site/src/data/types.ts` and reuse across `validators.ts`, `router.ts`, and `client.ts`.
   - Remove unused `PageRegistry.has()` and `FakeBrowserEnv.activeTimerCount()`.
   - Consolidate duplicate `FakeLocationHash`, `makeFakeFetch`, and `SiteManifest`/`SectionSnapshot` fixtures into `site/src/testing/fakes.ts` / `fixtures.ts`; switch `contract.test.ts` to explicit `it.skipIf(!CONTRACT_DIR)`.
4. **`infra/` & `tools/` & Docs**:
   - Deduplicate `EnvFactory` in `tools/issue_agent/` and consolidate `FakeRunner` into `tools/issue_agent/tests/fakes.py`.
   - Deduplicate internal validation between `handler.py`, `webhook.py`, and `github_dispatch.py` inside `infra/webhook-dispatch/` (keeping it self-contained).
   - Remove unused `die()` in `infra/agents-vm/lib.sh` and `infra/forecast-data/lib.sh`; split `migrate_legacy_layout` (39 LoC) and `install_app` (31 LoC) in shell setup scripts.
   - Update stale docs: expand root `README.md`, add `forecasting/README.md`, fix `infra/github/README.md` & `infra/github/app-setup.md` contradictions, update `requirements.txt` comment, refresh `docs/design/issue-*.md` status headers, and clean stale PR references in `forecast_data/README.md`, `infra/*/README.md`, and `docs/issue-agent.md`.

## 7. Delivery Plan (4 Focused PRs, Commits ≤ 200 LOC)

1. **PR 1 — `forecast_common/` foundation, deployer prep, and repo-root migrations (`status_page/`, `forecasting/`, `tools/`)**
   - Add `forecast_common/` (`clock.py`, `validation.py`, `files.py`, `subprocess_util.py`, `testing.py`, `README.md`, full boundary tests + `mypy` gate) and register `forecast_common/tests` in `tools/run_tests.py:REQUIRED_SUITES`.
   - Update `infra/deploy/forecast_deploy/deployer.py`, `infra/deploy/setup.sh`, and `infra/forecast-data/setup.sh` to copy `forecast_common/` alongside `forecast_data/` when staging a release (with boundary tests).
   - Migrate `status_page/`, `forecasting/`, and `tools/` to `forecast_common`, add `merge-history` CLI + `push_history.sh` integration, and add `mypy` gates to `tools/` and `infra/deploy/`.
2. **Owner Checkpoint (between PR 1 and PR 2 — ~2 min manual sync)**
   - Fix `.github/workflows/tests.yml:31-38` (remove duplicated `install deps` + `run all unit tests` steps).
   - Add `'forecast_common/**'` to `.github/workflows/deploy.yml` push `paths:`.
   - On `agents-vm`, run `sudo bash infra/deploy/setup.sh` so `/usr/local/lib/forecast-deploy` stages `forecast_common/`.
3. **PR 2 — `forecast_data/` migration, dead-code removal, and DuckDB/analytics/web refactor**
   - Migrate `forecast_data/` to `forecast_common` (deleting `forecast_data/boundaries/clock.py` and duplicate fakes/validators/typecheck boilerplate).
   - Remove confirmed dead code & superseded DuckDB rollup methods (per Q2).
   - Extract shared DuckDB cohort/hierarchy helpers (upgrading `forecasting/data_adapter.py`), refactor `duckdb_store.py`, `analytics.py`, `backup.py`, `ingest.py`, and `forecast_data/web/` (`< 30 LoC` functions, zero duplicate presets).
4. **PR 3 — `site/` SPA bug fix & cleanup**
   - Fix `RefreshController.start()` reload-restore bug + regression test, unify `SECTION_ID_RE`, remove dead methods, consolidate test fakes/fixtures, and tighten `contract.test.ts`.
5. **PR 4 — `infra/` cleanup, workflow template retirement/parity, shellcheck unification, and docs refresh**
   - Unify `shellcheck` tests across all 5 `infra/*/tests/` suites via `forecast_common.testing`, retire redundant workflow templates (per Q1) & test live `.github/workflows/` directly, remove dead shell `die()`, clean `infra/webhook-dispatch/` internal validation, split long shell functions, and refresh all READMEs & design doc status headers.

## 8. Open Alignment Questions

1. **Workflow templates (`infra/deploy/deploy.yml.template`, `infra/status-page/status-page.yml`)**: Both are byte-identical to live `.github/workflows/{deploy,status-page}.yml`, and existing tests check only the templates.
   - **Recommended:** Delete both templates, update `enable-pages.sh` to verify `.github/workflows/status-page.yml` exists, and point contract/security tests directly at `.github/workflows/{deploy,status-page}.yml` (matching `issue-agent.yml` and `tests.yml` tests so live drift is impossible).
   - *Alternative:* Keep the templates for future agent-proposed workflow diffs, and update tests to validate the live `.github/workflows/*.yml` files **plus** assert byte-for-byte parity with the templates.
2. **Superseded DuckDB rollup methods (`DuckDbParquetStore.query_hierarchy_rollup`, `query_fleet_aggregate`, `RollupPoint`, `FleetAggregatePoint`)**: Zero production callers remain (superseded by `AnalyticsService` and `DuckDbContextLoader`), only unit tests in `test_duckdb_store.py`.
   - **Recommended:** Remove them (~110 LoC of older `AT TIME ZONE` + `QUALIFY` SQL) so `AnalyticsService` and shared query helpers are the single source of truth.
   - *Alternative:* Keep them as public `DuckDbParquetStore` API and refactor them to share the faster `_hier_map` / `query_cohort_size` helpers.
3. **Two-step VM deploy sync for `forecast_common/`**: Because `/usr/local/lib/forecast-deploy` on `agents-vm` currently copies only `forecast_data/`, migrating `forecast_data/` to import `forecast_common` requires running `sudo bash infra/deploy/setup.sh` once on `agents-vm` and adding `'forecast_common/**'` to `.github/workflows/deploy.yml` between PR 1 and PR 2.
   - **Recommended:** Follow the 2-step rollout (PR 1 updates the deployer & migrates repo-root packages; quick owner sync on `agents-vm` + workflow files; PR 2 migrates `forecast_data/`).
   - *Alternative:* Keep `forecast_data/` self-contained (do not make it import `forecast_common`), limiting `forecast_common` to repo-root packages (`status_page`, `forecasting`, `tools`) and test helpers.
