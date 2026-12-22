# forecast

Electrical load data ingestion, probabilistic capacity-planning forecasting, walk-forward backtesting, deterministic architecture conformance gates, public GitHub Pages status site (`https://wlindley.github.io/forecast/`), and autonomous GitHub-issue agent infrastructure for `wlindley/forecast`.

## Repository Map

| Directory | Purpose |
|---|---|
| `forecast_common/` | Stdlib-only shared primitives and test helpers |
| `forecast_data/` | Pluggable 5-minute electrical load ingestion, analytical storage, GCS backup/restore, and private localhost explorer |
| `forecasting/` | Forecasting contracts, point-in-time context adapter, artifact store, active-forecaster schedule, scoring, and auto-promotion |
| `backtesting/` | Leak-free walk-forward backtesting, candidate verification, and Monte Carlo evaluation |
| `quality/` | Deterministic architectural conformance analyzers (DAG, function size/depth, test hygiene) and strict CI ratchet |
| `code_review/` | Advisory nightly qualitative LLM code review (BARS rubrics, quote grounding, quota guard) |
| `mutation_testing/` | Advisory nightly time-boxed rotating mutation testing |
| `status_page/` | Static JSON bundle builder, schema validator, and append-only history store for the public status site |
| `site/` | TypeScript + React + Vite static SPA published to GitHub Pages |
| `tools/` | Auto-discovering test runner (`tools/run_tests.py`) and GitHub issue-agent / PR-shepherd harness (`tools/issue_agent/`) |
| `infra/` | VM provisioning (`setup-vm.sh`, [`VM_SETUP.md`](infra/VM_SETUP.md)), thin workflow scripts (`workflows/`), auto-deploy, GitHub ruleset, and Cloud Run spend-cap / webhook functions |

Agent engineering rules live in [`AGENTS.md`](AGENTS.md).

## Running Tests

```bash
python3 -m pip install -r requirements.txt
python3 tools/run_tests.py
```

Pass one or more suite paths to run a subset (e.g. `python3 tools/run_tests.py forecast_common/tests quality/tests`).

## Product Goals & Decisions

Future agents should read and preserve these product-level goals and constraints when planning or implementing changes.

### Runtime Environment (`agents-vm`)
- Runs on a single GCE **`e2-medium`** VM (**2 vCPU, 3.8 GiB RAM, 30 GB `pd-balanced` disk, Ubuntu 24.04 LTS, Shielded VM, `us-west1-c`**) in dedicated GCP project `agents-wlindley`, with **no external IP** (inbound via IAP SSH only, outbound via Cloud NAT).
- One VM is shared across four isolated non-sudo Linux users: `forecast-agent` (issue/PR agent + nightly code review), `forecast-data` (5m ingestion, 5m forecasting, local web explorer), `forecast-deploy` (auto-deploy runner), and `forecast-backtest` (cgroup v2 bounded backtest runner). Keep memory and CPU usage conservative so no workload starves live ingestion or the agent.
- See [`infra/VM_SETUP.md`](infra/VM_SETUP.md) and [`infra/setup-vm.sh`](infra/setup-vm.sh) for provisioning or updating the VM.

### Forecasting & Data
- **Datasets & licensing:** Ingest free 5-minute (`300s` UTC) electrical load datasets — currently HeatpumpMonitor.org and NZ EMI GXP Load (CC BY 4.0 with attribution preserved), plus NYISO Real-Time Actual Load (`RT_ACTUAL_LOAD` / `pal`, 11 load zones rolling up to `NYCA`, public OASIS Postings CSVs with NYISO attribution preserved). Adding future grid/load sources must remain pluggable without changing core storage, analytics, CLI, or UI.
- **Data fidelity:** Preserve signed `load_kw` (negative net injection), never double-count embedded hierarchy nodes, and never silently forward-fill missing observations.
- **Canonical objective & horizons:** Capacity-planning scalar forecasts across three canonical horizons — **`1h` (`3600s`)**, **`1w` (`604800s`)**, and **`1m` (`30d` = `2592000s`)** — optimizing asymmetric pinball loss at `tau = 0.999` (999:1 shortfall-to-excess penalty), paired with coverage (`% forecast >= actual`), evaluated across the canonical benchmark suite (`heatpump/fleet_total`, `nz_emi/total/NZ`, plus 7 curated NZ EMI regions — Ashburton, Bay of Islands, King Country, Marlborough, Waitaki, Wellington, and West Coast — and 6 NYISO targets — `nyiso/total/NYCA` plus `N.Y.C.`, `LONGIL`, `WEST`, `NORTH`, and `CAPITL` — onboarded as auto-graduating `warmup` targets) using `mean(|actual|)` normalization (`wQL`) so signed net-export loads score cleanly. Models declare horizon/context limits via `can_predict()` so incompatible models skip cleanly rather than extrapolating invalidly, and abstentions count as coverage misses so coverage cannot be gamed.
- **Zero lookahead leakage:** All forecasting and backtesting must strictly use only data at or before `as_of_utc`; issued live forecasts are write-once and persisted permanently per `(series_id, horizon_seconds, target_quantile, target_utc)` for honest scoring.
- **Per-horizon active forecasters, isolated execution & weekly auto-promotion:** Each canonical horizon (`1h`, `1w`, `1m`) maintains its own independent active forecaster schedule, executed in isolated per-horizon worker subprocesses so a slow or failing model on one horizon cannot block another. Active-model switches may only take effect on **Pacific weekends** (`America/Los_Angeles` Sat/Sun) and can never be backdated. Weekly scheduled backtesting runs across all canonical horizons (`--horizon-seconds all`), and weekly auto-promotion (Sunday 17:00 Pacific) ranks verified canonical backtest candidates per horizon (excluding synthetic Monte Carlo and filtered runs) by equal-weighted geometric mean of `normalized_pinball_pct` across active gating series (with newly onboarded `warmup` series automatically graduating to `gating` per horizon once minimum slot, finite score, and abstention gates are met), enforcing horizon-specific minimum slot/age/cooldown gates, `<= 5%` abstention rate, and `>= 1%` relative improvement hysteresis over the current active model.

### Public Status Site & Privacy
- **Public dashboard scope:** Four unified views with Dual Light/Dark WCAG AA themes — **`Forecast`** (default home with 3-horizon `1h`/`1w`/`1m` deck lazy-loading split companion snapshots `active_model_{1h,1w,1m}.json` and `models_{1h,1w,1m}.json`, signed-load-safe Blended Headroom / Multi-Series / Single modes, and 2-model Leaderboard comparison), **`Data`** (unifying mode-aware Pipeline SLAs and the lazy-loaded Granularity Explorer with `7d`/`30d` native-5m metrics, `1h` overlay traces, and URL-hash persistence), **`Quality`** (unifying ordinal BARS qualitative review, interactive Module DAG, and deterministic Conformance & Mutation signals), and **`Ops`** (unifying cross-domain Exception Triage with Ops & Spend telemetry including token usage and "Estimated API-Equivalent `$`" spend).
- **Strict public privacy exclusions:** Never publish GCP billing, VM internals (CPU/RAM/disk), raw prompts/agent outputs/errors, GCS bucket URIs, or per-household IDs/metadata to the public site or `status-data` (entity-level series are only exported for sources explicitly marked with public grid node IDs, and private-entity aggregates enforce an active-entity floor).
- **Private explorer:** The interactive `forecast_data` web explorer (arbitrary date ranges, native 5-minute drilldown, and per-household inspection) remains strictly localhost-only (`127.0.0.1`), accessed over an IAP SSH tunnel — never exposed publicly.
- **Portability & live UX:** The static GitHub Pages site must stay path-portable (subpath or custom domain without code changes), auto-refresh data in place without disrupting reading or scroll position, and display viewer-local timestamps while storing canonical UTC.

### Code Quality & Review Philosophy
- **No vanity or composite scores:** Never publish composite decimal scores (e.g. `"8.4/10"`), raw LOC/velocity charts, or mean function length; use ordinal BARS anchor levels, tail counts, behavioral hotspots, and anti-Goodhart pincer metrics.
- **Strict CI conformance ratchet:** Deterministic architecture and test-hygiene violations are gated in CI with an allowlist that can only shrink; automated agents must not weaken `quality/contract/*` unless explicitly instructed.
- **Strictly advisory signals:** Coverage, nightly LLM code review, and nightly rotating mutation testing never gate PRs or merges, and LLM code review never feeds into `issue-agent` prompts.
- **LLM review boundaries:** Runs only on `main` (never PRs), keeps deterministic proxies hidden from the judge for independence, and pauses when Claude quota hits `>= 75%` (or quota telemetry is unavailable) to protect interactive quota.

### Autonomous Issue Agent & PR Shepherd
- **Subscription-quota cap:** Run headless `agy` under the owner's subscription quota (no uncapped pay-per-token API billing), falling back across models only on quota errors.
- **Strict trust boundary:** Act only on issues, PRs, and comments authored by the repo owner (`wlindley`) and marked agent replies; ignore all other users completely (never pass untrusted text into prompts) and never run fork/untrusted PR code on `agents-vm`.
- **Public log hygiene:** Public GitHub Actions logs print short per-thread summaries only; full raw agent transcripts stay private on the VM and in Cloud Logging.
- **Human-in-the-loop merge & fail-closed shepherding:** `main` requires a PR, 1 approval, and passing `unit-tests` on GitHub-hosted runners. On owner-authored PRs (where GitHub forbids self-approval), a standalone `approved` comment from `wlindley` (with no subsequent non-approval owner comment) authorizes the shepherd to countersign with a bot `APPROVE` review before merging or arming auto-merge, while keeping all other checks and guardrails enforced. The shepherd may auto-land an approved PR after a merge conflict *only* when both deterministic and agent checks agree the resolution either losslessly preserves both sides' semantics (including shared-line dedup, blank-line collapsing, bracket-interior wrapping/trailing commas, AST-verified Python import regrouping, structural JSON merges, identical add/add files, and non-`AGENTS.md` Markdown prose reflow) or applies a small mechanical test-file-only fixture adaptation (zero production edits, <= 15 lines, no removed tests, no added skips, non-decreasing assertions); any production semantic edit, CI fix, or hard red-line touch (`.github/workflows/`, `infra/deploy/`, `infra/agents-vm/`, `infra/budget-guard/`, `infra/webhook-dispatch/`, `AGENTS.md`, `quality/contract/layers.json`, or adding `quality/contract/allowlist.json` entries) disarms auto-merge and requires fresh owner approval.
- **Workflow ownership:** Automated agents must never modify `.github/workflows/` (and the `forecast-agent` GitHub App intentionally lacks `Workflows`, `Administration`, and `Secrets` permissions).
- **Manual-step handoff & close-time verification:** Whenever work requires manual owner steps, agents open a `manual-step` issue assigned to `wlindley` with copy-paste commands and a `## Verification` section; open `manual-step` issues stay silent until `wlindley` comments on them for help or clarification, and closing one as completed triggers read-only automated verification on the existing runner (reopening on concrete failure, leaving closed on pass or least-privilege unverifiable checks, and skipping "Not planned" closures).

### Infrastructure Security, Isolation & Cost Guardrails
- **GCP spend caps:** Dedicated GCP project with a `$40/month` budget; automatically stop `agents-vm` at `>= 100%` actual spend and unlink billing at `>= 150%` actual spend.
- **Least-privilege isolation:** Separate non-sudo Linux users with private `700` homes; `forecast-agent` cannot read data or secrets, and `forecast-data` holds zero GitHub credentials.
- **Auto-deploy trust boundary:** Merges to `main` auto-deploy `forecast_data`/`forecasting` with automatic health-check rollback; root-owned deploy trust anchors (`infra/deploy/`), host bootstrap (`infra/agents-vm/`), Cloud Run functions, and secrets remain manual-only and cannot self-modify.
- **Resource & backup guarantees:** Backtests run under strict cgroup v2 CPU/RAM/IO limits so they never starve live ingestion or agents; data and forecast logs have both repeatable upstream backfill and daily verified GCS backups.
