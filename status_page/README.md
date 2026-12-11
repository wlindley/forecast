# `status_page` — Static Status-Page Data Pipeline

Stdlib-only Python 3.12 package that collects status metrics, manages
append-only historical snapshots, and produces versioned, content-hashed JSON
artifacts (`data/manifest.json` + `data/sections/<id>.json`) for the
`wlindley/forecast` GitHub Pages status site
(design: [`docs/design/issue-42.md`](../docs/design/issue-42.md)).

## User / Consumer Guide

### CLI Usage
```bash
# Build data/manifest.json and data/sections/*.json into an output bundle root
python3 -m status_page build \
  --repo-dir . \
  --out-dir /tmp/site-dist \
  --history-dir /tmp/status-data \
  --trigger manual \
  --app-version dev

# Verify schema versions and SHA-256 content hashes before deploy
python3 -m status_page validate --out-dir /tmp/site-dist

# Inspect registered status-page sections (plain text or --json)
python3 -m status_page list-sections --json

# Import a validated external snapshot from loopback HTTP or a local file
python3 -m status_page import-external \
  --section active_model \
  --url http://127.0.0.1:8080/api/snapshots/active_model \
  --history-dir /tmp/status-data
```

Useful flags on `build`:
- `--strict`: fail the build (exit `1`) if any collector raises an exception
  instead of isolating that section to `status="error"`.
- `--no-write-history`: render the bundle without modifying `--history-dir`.

### Core Data Contracts (`status_page.models`)
- `SectionStatus`: `"ok" | "stale" | "pending" | "error"`
- `SectionCategory`: `"overview" | "forecasting" | "pipeline" | "quality" | "ops"`
- `SectionSnapshot`: immutable per-section JSON contract (`data/sections/<id>.json`).
  Derives `data_path`, canonical SHA-256 `content_hash`, and `to_manifest_entry()`
  from a single source of truth.
- `SiteManifest`: immutable top-level `data/manifest.json` polled by the static SPA
  to hot-swap changed sections or reload cleanly on app-bundle updates.
- `HistoryPoint`: immutable deduplicated time-series point keyed by `point_id`.

### Adding a New Section
- **External snapshot (e.g. pushed from `agents-vm` to `status-data`):**
  register an `ExternalSnapshotCollector(...)` in `create_default_registry()`
  (such as `code_review`, refreshed nightly by `code_review/` with a 48h
  freshness window). Missing files automatically emit `status="pending"`,
  overdue snapshots emit `status="stale"`, and corrupted files emit
  `status="error"`.
- **In-CI metric collector (e.g. code quality):**
  subclass `SectionCollector`, expose a frozen `SectionDescriptor`, return a
  `CollectionResult(snapshot, history_point, persist_latest=True)` from
  `collect(context)`, and register it in `create_default_registry()`.

### History Layout (`status-data` orphan branch)
- `meta.json` — `{"schemaVersion": 1, "updatedAt": "<iso-utc>"}`
- `snapshots/<section_id>/latest.json` — latest pre-aggregated snapshot
- `snapshots/<section_id>/history.jsonl` — append-only, chronologically sorted,
  deduplicated JSONL points

### Running Tests
```bash
python3 tools/run_tests.py status_page/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG
- `codecs.py` *(leaf)*: slug/SHA validation, recursive JSON freezing
  (`MappingProxyType` + `tuple`), canonical JSON, SHA-256 hashing (reuses
  `forecast_common.{clock,validation,files,subprocess_util}` across the package).
- `models.py` → `codecs.py`, `forecast_common`: frozen domain dataclasses & JSON codecs.
- `code_quality_models.py` → `forecast_common.validation`: frozen summary models
  & JSON codecs for the `code_quality` section.
- `boundaries/git.py` → `models.py`, `forecast_common`: `GitReader` ABC and
  `SubprocessGitReader` (inject `run_cmd` in tests).
- `boundaries/git_history.py` → `forecast_common`: `GitHistoryReader` ABC and
  `SubprocessGitHistoryReader` for commit-hygiene, hotspot, and merge-diff data.
- `boundaries/history.py` → `models.py`: `HistoryStore` ABC and `HistoryStoreError`.
- `boundaries/http.py` → `forecast_common.validation`: loopback-only `HttpFetcher`
  ABC, `HttpFetchError`, `validate_loopback_url`, and `UrllibHttpFetcher`
  (disables env HTTP proxies and enforces a 2 MiB cap).
- `boundaries/subprocess_runner.py` *(leaf)*: callable `SubprocessRunner` protocol for injected `run_cmd` fakes.
- `boundaries/test_runner.py` → `forecast_common.subprocess_util`: `TestSuiteRunner`
  ABC and `SubprocessTestSuiteRunner` wrapping `tools/run_tests.py --coverage`.
- `coverage_metrics.py` → `boundaries/{git_history,test_runner}`, `code_quality_models.py`:
  pure per-package branch coverage and latest-merge diff-coverage calculators.
- `git_metrics.py` → `boundaries/git_history`, `code_quality_models.py`:
  pure rolling 7-day commit-size hygiene, SLOC, and Top-15 Tornhill hotspot calculators.
- `history_store.py` → `boundaries/history.py`, `models.py`, `codecs.py`, `forecast_common`:
  atomic `FileSystemHistoryStore` and history-merge helpers.
- `external_import.py` → `boundaries/{history,http}.py`, `models.py`, `codecs.py`, `forecast_common`:
  validated `import_external_snapshot` persisting `latest.json` (history stripped)
  and deduplicated `history.jsonl` entries.
- `validator.py` → `models.py`, `codecs.py`: read-only `validate_bundle` + `ValidationError`.
- `collectors/base.py` → `codecs.py`, `history_store.py`, `models.py`, `forecast_common`:
  `SectionDescriptor`, `CollectionContext`, `CollectionResult`, `SectionCollector` ABC.
- `collectors/overview.py` → `collectors/base.py`, `models.py`, `forecast_common`:
  in-CI `OverviewCollector`.
- `collectors/code_quality.py` → `quality`, `boundaries/*`, `code_quality_models.py`,
  `coverage_metrics.py`, `git_metrics.py`, `collectors/base.py`, `models.py`, `forecast_common`:
  in-CI `CodeQualityCollector`.
- `collectors/external.py` → `collectors/base.py`, `history_store.py`, `models.py`:
  `ExternalSnapshotCollector` with freshness & corruption classification.
- `registry.py` → `collectors/*`, `models.py`: `CollectorRegistry` and
  `create_default_registry()`.
- `builder.py` → `boundaries/*`, `codecs.py`, `collectors/base.py`,
  `history_store.py`, `models.py`, `registry.py`, `validator.py`, `forecast_common`:
  `SiteBuilder`, `BuildConfig`, `BuildResult`, `BuildError`.
- `cli.py` / `__main__.py` → top-level thin CLI wiring (`build`, `validate`,
  `list-sections`, `merge-history`, `import-external`).

### Design Invariants
- **Zero external dependencies**: stdlib only so builds work in minimal CI and VM environments.
- **Single writer**: collectors are read-only; `SiteBuilder` owns all writes to
  `HistoryStore` and `out_dir`, writing section files before `data/manifest.json`.
- **Public-safe immutability**: all payloads are validated for strict JSON (no `NaN`/`Inf`,
  string keys only) and recursively frozen at construction time.
- **Boundary fakes only**: unit tests use `forecast_common.testing.FakeClock` and
  hand-written fakes in `status_page/tests/fakes.py` (`FakeGitReader`,
  `FakeGitHistoryReader`, `FakeHttpFetcher`, `FakeTestSuiteRunner`, `FakeRunCmd`,
  `InMemoryHistoryStore`) — no mocking frameworks.
- **Static typing**: `status_page/tests/test_typecheck.py` enforces `mypy` over all
  production and test modules in CI.
