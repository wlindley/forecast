# Issue #42: GitHub Pages Status Page Infrastructure

Status: **proposed (awaiting approval)**

## 1. Goals & Aligned Decisions

Build the extensible static-site infrastructure, data pipeline, historical metrics store, and live auto-refreshing SPA shell for `https://wlindley.github.io/forecast/`. Follow-up issues will plug individual domain pages into this foundation without refactoring core plumbing.

| Area | Decision |
|---|---|
| **Site stack** | Python 3.12 stdlib data pipeline (`status_page/`) + TypeScript / React / Vite static SPA (`site/`) |
| **History store** | Dedicated orphan git branch (`status-data`) behind a `HistoryStore` protocol |
| **Planned roadmap categories** | (1) System Overview *(shipped in #42)*; (2) Forecasting & Models (stitched active `Forecaster`, top-N leaderboard/backtests, exceedance log, promotion changelog); (3) Data Pipeline Health (source freshness, completeness, reconciliation parity, backup status); (4) Code Quality & Repo Health; (5) Ops & Harness (issue-agent turnaround/fallbacks, auto-deploy status, **token usage & estimated `$` spend**). **Excluded:** GCP billing, VM internals, raw prompts/outputs, per-household IDs. |
| **Update cadence** | On every push/merge to `main`, daily at `11:00 UTC` (`03:00 PST` / `04:00 PDT`), and `workflow_dispatch` |
| **Client auto-refresh** | Poll `data/manifest.json` every 60s (paused when hidden); hot-swap changed section JSONs in place; idle-defer reload + restore route/scroll when the app bundle changes |
| **URL & routing** | `https://wlindley.github.io/forecast/` with relative Vite `base: "./"` and hash routing (`#/`, `#/<section>`) so deep links never 404 on GitHub Pages and a custom domain requires zero code changes |

## 2. History Storage: Orphan `status-data` Branch vs. Subdirectory on `main`

- **Why not a subdirectory on `main`?**
  1. **Blocked by `protect-main`** (`infra/github/ruleset-main.json`): `main` requires a PR + 1 approving review + `unit-tests`. Neither `GITHUB_TOKEN` (Actions) nor `forecast-agent` can push directly to `main`, so automated snapshots would fail, spam daily manual PRs, or require weakening branch protection.
  2. **History pollution & merge conflicts**: 365+ nightly commits + post-merge commits crowd `git log`, risk CI trigger loops, and cause constant rebases for dev & `issue-agent` branches.
  3. **Checkout bloat**: every clone of `main` (including parallel `issue-agent` workspaces) materializes all historical snapshots on disk.
- **Downsides of the orphan `status-data` branch — and mitigations:**
  1. **Shared `.git` object store growth**: default `git clone` fetches all branches. *Mitigation*: store only compact pre-aggregated JSON/JSONL metrics (a few KB/day ≈ `< 5 MB/year`; never raw telemetry or logs) and support future rollup compaction inside `HistoryStore`.
  2. **Concurrent push races**: overlapping merges, nightly cron, and future `agents-vm` pushes can race. *Mitigation*: `concurrency: { group: status-page-deploy, cancel-in-progress: false }` plus a bounded `fetch → rebase → retry` helper (`infra/status-page/push_history.sh`) on append-only JSONL files.
  3. **Less discoverable in default GitHub UI**: requires switching branches to inspect raw history and a two-step Actions checkout. *Mitigation*: rendered live on the site and inspectable via `status_page` CLI / `git show status-data:...`.
  4. **Public immutable git history**: anything pushed is public forever. *Mitigation*: strict typed schema validation + explicit public-safe allowlist **before** writing snapshots (critical for future Ops/Harness token metrics derived from private `~/logs/agent-runs/*.json`).
- **Storage independence**: `status_page` depends only on the `HistoryStore` protocol (`FileSystemHistoryStore` on any local dir), so migrating off git later touches zero collectors or frontend code.

## 3. Data Contracts & Future-Page Extensibility

### History Layout (`status-data` branch)
```text
meta.json                           # { "schemaVersion": 1, "updatedAt": "<iso-utc>" }
snapshots/<section_id>/latest.json  # Latest pre-aggregated snapshot (CI or agents-vm push)
snapshots/<section_id>/history.jsonl # Append-only deduplicated points keyed by pointId
```

### Published Static Bundle (`site/dist/data/`)
- **`data/manifest.json`** (~1–2 KB, polled with `cache: "no-store"`):
  `{ schemaVersion, appVersion, generatedAt, trigger, gitSha, gitShortSha, gitCommitTime, sections: [{ id, category, title, status, updatedAt, dataPath, contentHash, summary }] }`
- **`data/sections/<section_id>.json`**:
  `{ schemaVersion, sectionId, category, title, generatedAt, status, freshnessMaxAgeSeconds, summary, payload, history }`
- **`status` enum**: `"ok" | "stale" | "pending" | "error"`.
- **Two collector modes** (so every roadmap category plugs in cleanly):
  1. **In-CI collectors** (`OverviewCollector`, future `CodeQualityCollector`): compute metrics from the checked-out repo during the Actions build and append a `HistoryPoint` to `history.jsonl`.
  2. **External snapshot collectors** (`ExternalSnapshotCollector` — ready for future `active_model`, `models`, `pipeline_health`, and `ops_harness` token spend): read pre-aggregated `snapshots/<id>/latest.json` + `history.jsonl` pushed from `agents-vm`, evaluate age against `freshnessMaxAgeSeconds` (`pending` if absent, `stale` if overdue), and emit into `data/sections/<id>.json`.

## 4. Architecture & Strict One-Way Module DAGs

### Python Pipeline (`status_page/`, zero external dependencies)
```mermaid
flowchart TD
  CLI["cli.py (build, validate, list-sections)"] --> BLD["builder.py (orchestrate, append history, atomic JSON + manifest)"]
  CLI --> REG["registry.py (CollectorRegistry + default wiring)"]
  CLI --> STORE["history_store.py (HistoryStore protocol + FileSystemHistoryStore)"]
  CLI --> GIT["boundaries/git.py (GitReader protocol + SubprocessGitReader)"]
  CLI --> CLK["boundaries/clock.py (Clock protocol + SystemClock)"]
  BLD --> REG
  BLD --> STORE
  BLD --> CLK
  BLD --> MOD["models.py (frozen types, validation, SHA-256 hash, JSON codecs)"]
  REG --> COL["collectors/{base,overview,external}.py"]
  COL --> GIT
  COL --> MOD
  STORE --> MOD
```

### Frontend Static SPA (`site/src/`, TypeScript + React + Vite + Vitest)
```mermaid
flowchart TD
  MAIN["main.tsx (thin mount)"] --> APP["App.tsx (shell wiring)"]
  APP --> LAY["components/Layout.tsx (nav, freshness badge, offline/updating states)"]
  APP --> RTR["state/router.ts (hash route parser & navigation)"]
  APP --> REF["state/refreshController.ts (manifest poller, diff hot-swap, idle reload + scroll restore)"]
  APP --> PREG["pages/registry.ts (pluggable PageDefinition registry)"]
  PREG --> OV["pages/OverviewPage.tsx (build SHA/trigger, section health, build history)"]
  PREG --> PH["pages/SectionPlaceholderPage.tsx (generic fallback for new/planned sections)"]
  REF --> CLI["data/client.ts (typed no-store fetch + runtime schema validator)"]
  CLI --> TYP["data/types.ts (immutable TS contracts mirroring Python models.py)"]
  REF --> BRW["boundaries/browser.ts (Fetch, Timer, Visibility, Storage, Scroll, Reload, Idle ports)"]
  RTR --> BRW
```

## 5. Auto-Refresh & Navigation Preservation Flow

1. On load, restore saved `{ route, scrollX, scrollY }` from `sessionStorage` if present (and `< 60s` old), then fetch `data/manifest.json` + active section JSON.
2. Poll `data/manifest.json` every `60s` (`cache: "no-store"`). Pause timer when `visibilityState === "hidden"`; poll immediately upon returning to `"visible"`.
3. When a newer manifest arrives:
   - **Data-only update** (`appVersion` unchanged): compare each section's `contentHash`, fetch only changed `dataPath` files, and swap into React state in place — preserving exact route, scroll position, filters, and future chart zoom.
   - **App-bundle update** (`appVersion` changed): write `{ route, scrollX, scrollY, savedAt }` to `sessionStorage`; if user interacted within the last `5s`, defer reload until idle (capped at `30s`), then reload cleanly.
4. Network failures never clear rendered data; the header badge surfaces `"Offline — retrying"` until the next poll succeeds.

## 6. Module Interfaces & Boundary Tests (TDD, Hand-Written Fakes Only)

| Module | Public Interface | Key Boundary Test Cases |
|---|---|---|
| `status_page/models.py` | Frozen `SectionStatus`, `SectionCategory`, `HistoryPoint`, `SectionSnapshot`, `ManifestEntry`, `SiteManifest`, `GitMetadata`; canonical SHA-256 `content_hash` | Rejects invalid section IDs (path traversal/uppercase), naive timestamps, non-JSON/NaN payloads, invalid status/category; deterministic canonical hashing across key orders |
| `status_page/boundaries/{clock,git}.py` | `Clock` (`SystemClock`), `GitReader` (`SubprocessGitReader` reading HEAD SHA, short SHA, ISO commit time) | Fake `run_cmd` parses git output; surfaces clean error on non-zero exit or malformed timestamp |
| `status_page/history_store.py` | `HistoryStore` protocol, `FileSystemHistoryStore` (`load_latest`, `save_latest`, `load_history`, `append_history`, `write_meta`) | Atomic temp+rename writes; idempotent `append_history` deduplicating by `point_id`; sorted chronological read; handles missing dir/files cleanly; rejects corrupted JSONL lines |
| `status_page/collectors/*` & `registry.py` | `SectionCollector` protocol, `OverviewCollector`, `ExternalSnapshotCollector`, `CollectorRegistry` | Duplicate section ID rejected; `OverviewCollector` emits git metadata + build history point + roadmap summary; `ExternalSnapshotCollector` classifies `pending` (missing), `ok` (fresh), `stale` (expired), `error` (corrupt) |
| `status_page/builder.py` & `cli.py` | `SiteBuilder.build(...)`, `validate_bundle(out_dir)`, `main(argv)` (`build`, `validate`, `list-sections`) | End-to-end build with fake clock/git + temp dirs; `validate` catches hash mismatch, missing section file, or schema mismatch; collector exception isolates into `status="error"` unless `--strict` |
| `site/src/data/client.ts` & `state/router.ts` | `fetchManifest`, `fetchSection`, `parseHashRoute`, `formatHashRoute` | Rejects malformed JSON/missing fields; preserves query params in hash routes; handles empty/unknown hashes safely |
| `site/src/state/refreshController.ts` | `RefreshController` over injected `BrowserPorts` (hand-written fakes, zero mocking libs) | Pauses polling when hidden and polls on focus; hot-swaps only changed `contentHash` sections; defers reload while user active and reloads on idle (or max wait); saves/restores scroll+route; retains data on transient offline error |
| `infra/status-page/` & `infra/agents-vm/` | `status-page.yml`, `push_history.sh`, `bootstrap.sh` (Node 22 LTS) | `bash -n`, `shellcheck -x`; `push_history.sh` bootstraps orphan branch & retries non-fast-forward push against local bare git remote; YAML contract test verifies triggers (`main` + `0 11 * * *` + `workflow_dispatch`), `cancel-in-progress: false`, and permissions |

## 7. Delivery Plan (4 Easy-to-Review PRs, Commits ≤ 200 LOC)

1. **PR 1 — `status_page/` core + VM Node.js prep**: `models.py`, `boundaries/{clock,git}.py`, `history_store.py`, unit tests, `status_page/README.md`, plus Node.js 22 LTS install in `infra/agents-vm/bootstrap.sh` (so `agents-vm` can run Vitest/Vite locally before PR 3).
2. **PR 2 — `status_page/` collectors, builder & CLI**: `collectors/{base,overview,external}.py`, `registry.py`, `builder.py`, `cli.py`, boundary tests, and `REQUIRED_SUITES` update in `tools/run_tests.py`.
3. **PR 3 — `site/` static SPA shell & Overview page**: Vite + React + TypeScript + Vitest scaffold, `data/`, `boundaries/`, `state/` (router + auto-refresh controller with full fake-based tests), `components/Layout`, `pages/{registry,OverviewPage,SectionPlaceholderPage}`, `site/README.md`.
4. **PR 4 — `infra/status-page/` Pages workflow template & history push helper**: `status-page.yml`, `push_history.sh`, setup/maintainer `README.md`, and `infra/status-page/tests/` (added to `REQUIRED_SUITES`).

## 8. One-Time Owner Actions (`wlindley`)

1. **After PR 1 (on `agents-vm` via IAP SSH)**: re-run `sudo bash /tmp/forecast/infra/agents-vm/bootstrap.sh` so `node` / `npm` (Node 22 LTS) are available for local TDD on PR 3 and future frontend issues.
2. **After PR 3 (`.github/workflows/tests.yml`)**: inside the existing `unit-tests` job (keeping the single job name so `infra/github/tests/test_ruleset.py` stays green), add `actions/setup-node@v4` (Node 22) + `npm --prefix site ci && npm --prefix site test && npm --prefix site run build` (and clean up the duplicate lines 35–38 in `tests.yml`).
3. **After PR 4 (GitHub UI + workflow copy)**: enable **Settings → Pages → Source: GitHub Actions**, copy `infra/status-page/status-page.yml` to `.github/workflows/status-page.yml`, and run `workflow_dispatch` (or merge a commit) to publish `https://wlindley.github.io/forecast/`.
