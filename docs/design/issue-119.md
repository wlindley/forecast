# Design Plan: Data Pipeline Health & Ops/Harness Status Pages (#119)

**Status:** Approved & Implementing (3 PRs)
**Issue:** [#119](https://github.com/wlindley/forecast/issues/119)
**Related:** [`docs/design/issue-42.md`](./issue-42.md) (status-page architecture), [`docs/design/issue-59.md`](./issue-59.md) (pricing/quota conventions)

---

## 1. Goals & Approved Requirements

Replace the remaining two `SectionPlaceholderPage` sections (`#/pipeline_health` and `#/ops_harness`) with end-to-end collectors, schema-validated snapshots, and dedicated React dashboards:

1. **Data Pipeline Health (`#/pipeline_health`)**:
   - All 5 cards: Source Freshness & Lag, 5m Completeness (`24h`/`7d`/`30d`), Reconciliation Parity, Recent Ingest/Reconcile Runs, and GCS Backup Status, plus a 30-day daily completeness & freshness trend chart.
   - Per-source freshness SLAs so optional missing live API keys (e.g. `nz_emi` running on daily historical CSV reconciliation only) never permanently flag the page degraded:
     - Live-enabled source: `warn > 1h` (3,600s), `stale > 6h` (21,600s)
     - Reconciled-only source: `warn > 36h` (129,600s), `stale > 72h` (259,200s)
     - Backups: `warn > 30h` (108,000s), `stale > 48h` (172,800s)
2. **Ops & Harness (`#/ops_harness`)**:
   - All 4 operational signal groups (strictly excluding GCP billing, VM internals like CPU/RAM/disk, and raw prompts/outputs):
     1. Issue-agent & shepherd throughput/reliability (`~/logs/agent-runs/*.json`) with 30-day trend.
     2. Unified token usage, Estimated API-Equivalent `$` spend (`7d`/`30d`/`mtd`) across `issue_agent`, `shepherd`, and `code_review` (by workload & model family) + latest `agy usage --json` quota headroom.
     3. Auto-deploy (`forecast-data`) live release (`/opt/forecast-data/current/release.json`) + recent `deploy.yml` outcomes.
     4. Core GitHub Actions workflow health (`issue-agent`, `deploy`, `tests`, `status-page`, `code-review`, `mutation-testing`, `agy-smoke`).
3. **Public Privacy Allowlist on `status-data`**:
   - `pipeline_health`: redact GCS `bucket_uri` (publish only snapshot age, file count, total bytes, and 12-char `manifestSha256Prefix`) and suppress raw `ingest_runs.detail` exception strings.
   - `ops_harness`: publish aggregates plus a strictly allowlisted `recentRuns` table (`timestamp`, `kind`, `number`, `model`, `modelFamily`, `status`, `action`, `durationSeconds`, token counts, `estimatedUsd` — zero raw `output` or `error` text).
4. **Shared Pricing Semantics**:
   - Single stdlib-only rate table in `forecast_common.pricing` (re-exported via `forecast_common`), reused by both `code_review` and `status_page`. Explicitly labeled "Estimated API-Equivalent $", with no arbitrary dollar cap bar.
5. **Publish Cadence & Consolidated `agents-vm` Workflow**:
   - Daily at `10:30 UTC` (plus `workflow_dispatch`) before the `11:00 UTC` GitHub Pages deploy, preserving `forecast-data` / `forecast-agent` user isolation via loopback `http://127.0.0.1:8080/api/snapshots/pipeline_health`.
   - Shipped as a canonical workflow template (`infra/status-page/agents-vm-snapshots.yml`) and an idempotent owner install script (`infra/status-page/install-agents-vm-snapshots.sh`).
6. **3-PR Rollout**:
   - **PR 1 (`issue-119-pr1-pipeline-health`)**: `forecast_data` snapshot builder + `/api/snapshots/pipeline_health` + `site` `PipelineHealthPage`.
   - **PR 2 (`issue-119-pr2-ops-harness`)**: `forecast_common` shared pricing + `code_review` refactor + `status_page` `ops_harness` collector/CLI + `site` `OpsHarnessPage`.
   - **PR 3 (`issue-119-pr3-snapshot-publisher`)**: consolidated `agents-vm` workflow template + one-time install script + tests/docs.

---

## 2. Architecture & Strict One-Way Module DAGs

All changes respect `quality/contract/layers.json` with zero new allowlist entries:

```
forecast_common (stdlib-only leaf)
  └── pricing.py (re-exported via forecast_common.__init__)
        ├── code_review/pricing.py + telemetry.py
        └── status_page/ops_harness.py

forecast_data (allowedDeps: forecast_common; never imports status_page)
  models.py (+ ReconciliationAudit, IngestRun, BackupRecord)
    ├── state.py (re-exports records)
    └── storage/duckdb_store.py (+ read_reconciliation_audits, read_ingest_runs, read_backups)
          └── analytics.py (+ get_daily_completeness)
                └── pipeline_health.py (build_pipeline_health_snapshot)
                      └── web/app.py (/api/snapshots/pipeline_health)
                            └── cli.py (serve + snapshot-health)

status_page (allowedDeps: forecast_common, quality)
  boundaries/ops.py (AgentLogReader, CodeReviewSpendReader, QuotaReader,
                     DeployReleaseReader, GitHubActionsReader)
    └── ops_harness.py (build_ops_harness_snapshot)
          └── cli.py (collect-ops-harness)

site/src (TypeScript / React SPA)
  data/{pipelineHealthTypes,pipelineHealthValidator}.ts -> components/PipelineHealth*.tsx -> pages/PipelineHealthPage.tsx
  data/{opsHarnessTypes,opsHarnessValidator}.ts -> components/OpsHarness*.tsx -> pages/OpsHarnessPage.tsx
```

---

## 3. JSON Contracts (Schema v1)

Both producers emit `SectionSnapshot`-compatible JSON validated by `status_page.models.SectionSnapshot.from_dict` and verified end-to-end in `site/tests/test_site.py` -> `site/src/data/contract.test.ts`:

### `pipeline_health` (`sectionId: "pipeline_health"`, `category: "pipeline"`)
- `payload.slas`: configured threshold seconds (`liveWarnSeconds`, `liveStaleSeconds`, `reconciledWarnSeconds`, `reconciledStaleSeconds`, `backupWarnSeconds`, `backupStaleSeconds`).
- `payload.sources[]`: per-source freshness, `mode` (`"live" | "reconciled_only"`), `healthStatus`, lag, observation/entity counts, and `completeness` for `24h`, `7d`, `30d`.
- `payload.dailyCompleteness30d[]`: per-source 30-day UTC daily completeness series (`date`, `expectedSlots`, `validSlots`, `completenessPct`, `activeEntities`).
- `payload.reconciliation`: per-source parity rollups and latest 20 trading-day audit rows.
- `payload.ingestRuns`: `summary24h`, `summary7d`, and latest 25 privacy-sanitized run records (no `detail`).
- `payload.backups`: `healthStatus`, `totalCount`, `latest`, and latest 10 redacted backup records (no `bucketUri`, 12-char `manifestSha256Prefix`).
- `history[]`: one daily `HistoryPoint` (`YYYY-MM-DD-pipeline_health`) tracking per-source lag & completeness plus backup age.

### `ops_harness` (`sectionId: "ops_harness"`, `category: "ops"`)
- `payload.repository`, `payload.generatedAt`, `payload.spendBasis` (`"estimated_api_equivalent_usd"`), `payload.rateTable`.
- `payload.agentThroughput`: `windows` (`7d`, `30d`, `mtd`) with counts by kind (`issue`, `pr`, `shepherd`), success/error rates, median/p95 duration, model split, fallback rate; `dailyTrend30d[]`; strictly allowlisted `recentRuns[]` (latest 30, zero `output`/`error`).
- `payload.spendAndQuota`: `windows` (`7d`, `30d`, `mtd`) with combined tokens & estimated USD broken down by workload (`issue_agent`, `shepherd`, `code_review`) and model family (`opus`, `sonnet`, `haiku`, `gemini`, `other`); plus `quota` headroom from `agy usage --json`.
- `payload.autoDeploy`: live `release` from `/opt/forecast-data/current/release.json` + recent `deploy.yml` runs & 30d pass rate.
- `payload.workflowHealth[]`: status, pass rate, and latest run metadata for the 7 core workflows.
- `history[]`: one daily `HistoryPoint` (`YYYY-MM-DD-ops_harness`) tracking runs, success rate, tokens, estimated USD, and quota %.

---

## 4. Boundary Test Matrix

- **PR 1**:
  - `forecast_data`: SLA boundary tests (live vs reconciled-only vs backup at exact thresholds), 24h/7d/30d completeness & 30d daily trend queries, privacy redaction assertions (zero `bucket_uri`, zero `detail`), `/api/snapshots/pipeline_health` HTTP tests, CLI `snapshot-health` tests, read-only SQLite staging tests.
  - `site`: `pipelineHealthValidator.test.ts` (valid + malformed/out-of-range rejection), `PipelineHealthPage` render tests (populated + pending), Python->TS end-to-end contract test.
- **PR 2**:
  - `forecast_common` & `code_review`: shared `pricing.py` unit tests + existing `code_review` tests unchanged.
  - `status_page`: `test_ops_harness.py` with hand-written boundary fakes (window math, median/p95 duration, fallback rate, unified workload+family spend, quota parsing, missing/corrupt logs, privacy assertion that raw `output`/`error` never leak into JSON), CLI `collect-ops-harness` tests.
  - `site`: `opsHarnessValidator.test.ts`, `OpsHarnessPage` render tests, Python->TS end-to-end contract test.
- **PR 3**:
  - `infra/status-page`: YAML contract & security invariant tests on `agents-vm-snapshots.yml` (no `pull_request*`, loopback-only URLs, least-privilege permissions, concurrency group), `bash -n` + `shellcheck -x`, and dry-run/idempotent/legacy-cleanup tests on `install-agents-vm-snapshots.sh`.
