# Issue #64: Code Quality (Phase 3a) — Nightly Rotating Mutation Testing

Status: **implemented** (approved by owner `wlindley`)

## 1. Goals, Core Invariants & Scope

Build a **time-boxed, hotspot-ordered nightly mutation testing pipeline** that measures unit-test assertion strength (catching tautological or assertion-free tests missed by line/branch coverage), persists rotating per-module mutation snapshots to the `status-data` orphan branch, and surfaces mutation scores & surviving mutants on the **Code Quality** status page (`#code_quality`).

### Non-Negotiable Invariants
- **No custom AST mutator**: delegate mutation generation and execution to an established Python tool (`cosmic-ray>=8.3,<9` + `pytest>=8,<9`, isolated behind `MutationRunner(ABC)`). Keep `requirements.txt` and `tools/run_tests.py` `unittest`-based; install mutation/pytest tooling only in the nightly mutation workflow.
- **GitHub-hosted `ubuntu-latest` only**: never runs on self-hosted `agents-vm`, requires zero LLM calls or custom secrets, and uses `permissions: contents: write` + `infra/status-page/push_history.sh` to update `status-data`.
- **Strictly advisory in Phase 3a**: never gates PRs, never turns diff coverage into a gate, and degrades gracefully when `snapshots/mutation/latest.json` is absent or corrupt.
- **Zero new allowlist entries**: all new Python & TypeScript code passes `quality/tests/test_conformance.py`, `mypy`, and `site/tests/test_site.py` cleanly.
- **Reuse existing repo primitives**: `quality` public facade for module discovery, `status_page` public facade for Tornhill hotspots (`compute_hotspots`), `GitReader`/`GitHistoryReader`, and `FileSystemHistoryStore`, `forecast_common` for clock/validation/files/subprocess helpers, and `infra/status-page/push_history.sh` verbatim.

### Explicitly Out of Scope (Deferred)
- Diff branch coverage PR gating.
- Temporal coupling, cognitive complexity, and Tidy-First issue-link queue.
- Direct edits to `.github/workflows/` or duplicate workflow templates under `infra/`.

---

## 2. Architecture & Strict One-Way Module DAGs

### 2.1 Package Placement & `quality/contract/layers.json`

Add a new stdlib-only top-level package **`mutation_testing/`** at **Band 2** in `quality/contract/layers.json` (exact architectural mirror of `code_review/` from Issue #59):

```json
{
  "name": "mutation_testing",
  "root": "mutation_testing",
  "importRoots": ["mutation_testing"],
  "allowedDependencies": ["forecast_common", "quality", "status_page"],
  "publicEntrypoints": ["mutation_testing"],
  "entrypoints": ["mutation_testing/cli.py", "mutation_testing/__main__.py"]
}
```

**Why Band-2 `mutation_testing/` instead of placing inside `quality/`?**
- `quality/` is Band 0 (`allowedDependencies: []`) and `status_page/` depends on `quality/`. Placing the mutation runner inside `quality/` would make reusing `status_page` (`compute_hotspots`, `FileSystemHistoryStore`, `GitReader`, `GitHistoryReader`, `SectionSnapshot`, `HistoryPoint`) and `forecast_common` impossible without violating `layers.json` and introducing a `quality <-> status_page` cycle.
- At Band 2, `mutation_testing/` imports `forecast_common`, `quality`, and `status_page` strictly through their existing public facades (**zero edits to `quality/__init__.py` or `status_page/__init__.py`**, **zero deep imports**).
- `status_page/collectors/code_quality.py` (Band 1) reads `snapshots/mutation/latest.json` through `context.history_store.load_latest("mutation")` — **zero dependency** from `status_page` onto `mutation_testing`.
- Register `"mutation_testing/tests"` in `REQUIRED_SUITES` (`tools/run_tests.py`).

### 2.2 Internal `mutation_testing/` Module DAG (Strictly One-Way)

```mermaid
flowchart TD
  MAIN["__main__.py"] --> CLI["cli.py (thin CLI entrypoint)"]
  CLI --> FACADE["__init__.py (public facade)"]
  FACADE --> PIPE["pipeline.py (rotating nightly orchestrator)"]
  FACADE --> MOD["models.py (frozen domain models & JSON codecs)"]
  FACADE --> BND["boundaries/__init__.py"]
  BND --> RUN["boundaries/runner.py (MutationRunner ABC + CosmicRayMutationRunner)"]
  PIPE --> BND
  PIPE --> DISC["discovery.py (module discovery, suite mapping, content hashing)"]
  PIPE --> SCHED["scheduler.py (staleness x hotspot priority & skip logic)"]
  PIPE --> SNAP["snapshot_builder.py (SectionSnapshot & HistoryPoint assembly)"]
  PIPE --> MOD
  PIPE --> QUAL["quality (public facade)"]
  PIPE --> SP["status_page (public facade)"]
  PIPE --> FC["forecast_common"]
  DISC --> QUAL
  DISC --> SP
  DISC --> MOD
  SCHED --> MOD
  SNAP --> MOD
  SNAP --> SP
  SNAP --> FC
  RUN --> MOD
  RUN --> FC
  MOD --> FC
```

*(Note: `cli.py` imports only from `mutation_testing`, `forecast_common`, and `status_page` public facades so `thin_entrypoint` has zero violations. Every fake in `mutation_testing/tests/fakes.py` subclasses `MutationRunner`, `Clock`, `GitReader`, `GitHistoryReader`, or `HistoryStore` so `fake_missing_boundary` stays at zero.)*

### 2.3 `status_page/` & `site/` Integration DAG

```mermaid
flowchart TD
  CQ["status_page/collectors/code_quality.py"] --> MUTREAD["status_page/mutation_reader.py (parse optional snapshots/mutation/latest.json)"]
  CQ --> GITM["status_page/git_metrics.py (+ optional mutation join on HotspotEntry)"]
  CQ --> CQMOD["status_page/code_quality_models.py (+ MutationSummary & HotspotEntry mutation fields)"]
  MUTREAD --> CQMOD
  GITM --> CQMOD
  CQP["site/src/pages/CodeQualityPage.tsx"] --> HSC["site/src/components/HotspotsAndCoverageCards.tsx (+ Mutation Score & age badge column)"]
  CQP --> MTC["site/src/components/MutationTestingCard.tsx (KPIs, rotating progress, collapsible survivors)"]
  MTC --> HSC
  CQP --> VAL["site/src/data/validators.ts -> codeQualityValidator.ts (+ parseMutationSummary)"]
  VAL --> TYP["site/src/data/types.ts (+ MutationSummary, MutationModuleSummary, SurvivingMutant)"]
```

---

## 3. Mutation Tool Adapter (`CosmicRayMutationRunner`)

### 3.1 Why `cosmic-ray` (`>=8.3,<9`) + `pytest` (`>=8,<9`)
- **Documented structured output**: `cosmic-ray dump <session.sqlite>` emits deterministic NDJSON `[work_item, work_result]` pairs with exact `module_path`, `operator_name` (e.g. `core/ReplaceGtWithGtE`), `start_pos` (`[line, col]`), `test_outcome` (`killed` | `survived` | `incompetent`), `worker_outcome` (`normal` | `timeout` | `exception`), and unified `diff` — avoiding fragile TUI scraping or undocumented `.meta` internals.
- **Per-module isolation without touching the repo**: each module executes inside a temporary directory with a generated TOML config and `session.sqlite`, copying the repo into a clean temporary working tree (excluding `.git`, `node_modules`, `__pycache__`) so even a hard timeout or process kill can never leave a mutated `.py` file in the checkout.
- **Arbitrary `test-command` & `PYTHONPATH`**: supports every package layout cleanly, including `tools/issue_agent/` (`PYTHONPATH=.:tools`).
- **Fast, assertion-focused mutant tests**: test command runs `pytest -q -x --no-header --tb=no <suite_dir> --ignore-glob=*test_typecheck.py --ignore-glob=*test_conformance.py --ignore-glob=*test_site.py` with `STATUS_PAGE_SKIP_CODE_QUALITY_TESTS=1`, excluding slow static-analysis/repo-wide gates so mutants are killed strictly by unit test assertions.
- **Swappable**: isolated behind `MutationRunner(ABC)` so an alternative adapter (e.g. `MutmutRunner`) can be swapped in without touching pipeline, scheduler, snapshot, or UI code.

### 3.2 `MutationRunner` Boundary Interface (`mutation_testing/boundaries/runner.py`)

```python
@dataclass(frozen=True)
class MutationToolInfo:
    tool_name: str      # e.g. "cosmic-ray"
    tool_version: str   # e.g. "8.3.9"

    @property
    def version_key(self) -> str:
        return f"{self.tool_name}:{self.tool_version}"

@dataclass(frozen=True)
class ModuleMutationRequest:
    repo_dir: Path
    module_path: str              # POSIX relative path, e.g. "status_page/git_metrics.py"
    package: str
    test_suite_dir: str           # e.g. "status_page/tests"
    pythonpath_entries: tuple[str, ...]
    per_mutant_timeout_seconds: float
    module_timeout_seconds: float # remaining wall-clock budget for this module

@dataclass(frozen=True)
class ModuleMutationOutcome:
    killed: int
    survived: int
    timeout: int
    incompetent: int
    survivors: tuple[SurvivingMutant, ...]  # capped to top 10, sorted by (line, operator, summary)
    timed_out_budget: bool = False          # True if module hit module_timeout_seconds mid-run

class MutationRunner(ABC):
    @abstractmethod
    def tool_info(self) -> MutationToolInfo: ...

    @abstractmethod
    def run_module(self, request: ModuleMutationRequest) -> ModuleMutationOutcome: ...
```

---

## 4. Module Discovery, Suite Mapping & Rotation Scheduler

### 4.1 Target Module Discovery (`mutation_testing/discovery.py`)
- Uses `quality.discover_repo(repo_dir, contract)` filtered to `DEFAULT_TARGET_PACKAGES`:
  `("forecast_data", "forecasting", "forecast_common", "quality", "status_page", "code_review", "tools", "mutation_testing")`.
- Excludes non-substantive files:
  - `__init__.py` and `__main__.py` (re-export facades / thin launchers).
  - Files with `count_production_sloc(path) == 0`.
  - Test helper module `forecast_common/testing.py`? Kept eligible if covered by `forecast_common/tests` (it has real validation/helper logic in `FakeClock` and `assert_mypy_passes`!).
- **Suite mapping** (longest-prefix match against discovered `*/tests/` directories):
  - `tools/issue_agent/*.py` → `tools/issue_agent/tests` (`PYTHONPATH=.:tools`)
  - `tools/run_tests.py` → `tools/tests` (`PYTHONPATH=.`)
  - `<pkg>/**/*.py` → `<pkg>/tests` (`PYTHONPATH=.`)
  - Modules without a matching test suite directory are excluded cleanly.
- **Content hashes**:
  - `module_sha256`: SHA-256 of raw file bytes.
  - `test_suite_sha256`: deterministic SHA-256 over all sorted `*.py` files inside the mapped `test_suite_dir` (encoding relative path + file bytes), so any test edit or newly added test invalidates the cache for that package.

### 4.2 Staleness × Tornhill Hotspot Ordering & Content-Hash Skip (`mutation_testing/scheduler.py`)

For each eligible module `m`, compute `cache_key = MutationCacheKey(m.path, m.module_sha256, m.test_suite_sha256, tool_info.version_key)`, look up prior `ModuleMutationRecord | None` from `snapshots/mutation/latest.json`, and look up `hotspot_rank` from `status_page.compute_hotspots(..., limit=10_000)` (default `0.0` when 0 revisions in 90d).

1. **Content-hash skip**: skip `m` as fresh when `not force`, `prev is not None`, `prev.cache_key == cache_key`, and `age_days < stale_days` (default `14` days, configurable via `--stale-days`).
2. **Priority tiers among due modules**:
   - **Tier 0 — Unmeasured (`prev is None`)**: sorted by `(-hotspot_rank, -sloc, path)`. Populates baseline scores across the codebase fastest, hottest files first.
   - **Tier 1 — Content/test/tool changed (`prev.cache_key != cache_key`)**: sorted by `(-hotspot_rank, -age_days, -sloc, path)`. Re-tests modified hot modules on the next nightly run.
   - **Tier 2 — Stale rotation or `--force` (`prev.cache_key == cache_key`)**: sorted by `(-(age_days * (hotspot_rank + 0.1)), -age_days, -hotspot_rank, path)`. The `+ 0.1` floor guarantees low-churn modules (`hotspot_rank == 0.0`) still rotate steadily without starvation.
3. **Time-budget & cap loop**:
   - Before each module, check `max_modules` (`> 0` cap for smoke tests; `0` = unlimited within budget) and `elapsed_seconds >= time_budget_seconds` (default `20 * 60 = 1200s`, tracked via injected monotonic clock).
   - Pass `remaining_seconds = max(1.0, time_budget_seconds - elapsed)` to `runner.run_module(...)`.
   - If `outcome.timed_out_budget` is `True`, discard partial counts, keep any prior cached record for that module, set `time_budget_reached = True`, and stop cleanly (ensuring every persisted module record reflects a complete run).
   - Preserve cached records for skipped/unvisited existing files; prune records for deleted files.

---

## 5. Data Contracts & `status-data` Persistence

### 5.1 `snapshots/mutation/latest.json` & `history.jsonl`

Persisted via `status_page.FileSystemHistoryStore` (`section_id="mutation"`, `category=SectionCategory.QUALITY`, `title="Mutation Testing"`), so `infra/status-page/push_history.sh` (`status_page merge-history`) merges `history.jsonl` and syncs `latest.json` with **zero changes to `push_history.sh`**.

**Score formula**: `total = killed + survived + timeout` (`incompetent` excluded from denominator); timeouts caused by mutants count as detected, so `mutationScorePct = round(((killed + timeout) / total) * 100.0, 1)` when `total > 0` else `None`. Overall score is weighted across all measured modules (`(totalKilled + totalTimeout) / totalMutants * 100`).

**`snapshots/mutation/latest.json` (`SectionSnapshot.payload`)**:
```json
{
  "repository": "wlindley/forecast",
  "evaluatedSha": "<40-char git sha>",
  "toolName": "cosmic-ray",
  "toolVersion": "8.3.9",
  "modulesEvaluatedNow": 12,
  "modulesSkippedFresh": 45,
  "eligibleModuleCount": 90,
  "measuredModuleCount": 57,
  "elapsedSeconds": 412.5,
  "timeBudgetSeconds": 1200,
  "timeBudgetReached": false,
  "totalKilled": 1420,
  "totalSurvived": 210,
  "totalTimeout": 18,
  "totalMutants": 1648,
  "overallMutationScorePct": 87.3,
  "modules": [
    {
      "path": "status_page/git_metrics.py",
      "package": "status_page",
      "evaluatedSha": "<40-char sha when evaluated>",
      "evaluatedAt": "2026-12-09T10:05:12Z",
      "moduleSha256": "<64-hex>",
      "testSuiteSha256": "<64-hex>",
      "toolVersion": "cosmic-ray:8.3.9",
      "killed": 82,
      "survived": 8,
      "timeout": 2,
      "total": 92,
      "mutationScorePct": 91.3,
      "survivors": [
        {
          "line": 156,
          "operator": "core/ReplaceGtWithGtE",
          "summary": "- if age > max_window_days: | + if age >= max_window_days:"
        }
      ]
    }
  ]
}
```

**`snapshots/mutation/history.jsonl` (`HistoryPoint.metrics`)**:
Compact point (`pointId = f"{iso_utc}-{short_sha}-mutation"`) containing `gitShortSha`, `toolName`, `toolVersion`, `eligibleModuleCount`, `measuredModuleCount`, `modulesEvaluatedNow`, `totalMutants`, `totalKilled`, `totalSurvived`, `totalTimeout`, `overallMutationScorePct`, `elapsedSeconds`, `timeBudgetReached`.

### 5.2 `CodeQualityCollector` Integration (`status_page/collectors/code_quality.py`)

- Calls `load_mutation_summary(context.history_store, context.generated_at)` (`status_page/mutation_reader.py`):
  - Missing snapshot → `MutationSummary(available=False, status="pending", reason="Awaiting first nightly mutation testing run.", ...)`.
  - Corrupt snapshot (`HistoryStoreError` or schema error) → `MutationSummary(available=False, status="unavailable", reason="Corrupt mutation snapshot: ...", ...)` (never crashes `CodeQualityCollector`).
  - Valid snapshot → `status="ok"` (or `"stale"` if snapshot age > 48h), `coveragePct = round(measured / eligible * 100, 1)`, modules sorted weakest-score / most-survivors first.
- **Hotspots join (`status_page/git_metrics.py` & `code_quality_models.py`)**:
  - Extend `HotspotEntry` with optional fields (default `None` for full backward compatibility): `mutation_score_pct` (`mutationScorePct`), `survived_count` (`survivedCount`), `mutation_evaluated_at` (`mutationEvaluatedAt`).
  - Update `weakly_tested` rule: `rank >= 0.5 and ((cov is not None and cov < 80.0) or (mut_score is not None and mut_score < 70.0))`.
- **Payload & history**:
  - Attach `"mutation": mutation_summary.to_dict()` to `code_quality` payload.
  - Append compact fields `overallMutationScorePct`, `mutationMeasuredModules`, `mutationTotalSurvivors`, `mutationToolVersion` to `code_quality` `HistoryPoint.metrics`.

---

## 6. Frontend UI (`site/src/`)

- **`site/src/data/types.ts` & `site/src/data/codeQualityValidator.ts`**:
  - Add optional `mutationScorePct`, `survivedCount`, `mutationEvaluatedAt` on `HotspotEntry` (defaults to `null` if omitted in legacy payloads; strictly validated when present).
  - Add `SurvivingMutant`, `MutationModuleSummary`, `MutationSummary`, and optional `mutation?: MutationSummary` on `CodeQualityPayload`.
  - Validate `evaluatedSha` with `HEX_SHA_RE`, numeric bounds (`>= 0`, scores `<= 100`), and survivor fields.
  - Seed a live Python-emitted `mutation` snapshot inside `site/tests/test_site.py` so `contract.test.ts` validates the end-to-end Python → `status_page build` → TypeScript contract.
- **`site/src/components/HotspotsAndCoverageCards.tsx`**:
  - Add a **Mutation Score** column to the Top-15 Behavioral Hotspots table displaying `XX.X%` + relative age badge (e.g. `2d ago`, computed deterministically from `snapshot.generatedAt` vs `row.mutationEvaluatedAt`) or `—` when unmeasured.
- **`site/src/components/MutationTestingCard.tsx`** (rendered in `CodeQualityPage.tsx`):
  - Header with tool name/version pill and status badge (`Advisory` / `Pending` / `Stale` / `Unavailable`).
  - KPI tiles: weighted overall mutation score, rotating coverage (`measured/eligible` + progress bar), total survivors (with killed/timeout counts), and last run summary (modules evaluated, elapsed time, budget-reached indicator).
  - Per-module table sorted weakest-first with GitHub blob links at `module.evaluatedSha`, score %, killed/survived/timeout, age badge, and collapsible `<details>` listing top surviving mutants linking directly to `https://github.com/<repo>/blob/<evaluatedSha>/<path>#L<line>`.
  - Strict `:root` CSS custom properties only (zero raw hex/rgb literals, WCAG AA compliant).

---

## 7. Nightly Workflow Documentation (`docs/mutation-testing.md`)

Consistent with `#51` Q1 and `#59`, we will **not** create a duplicate template YAML under `infra/` or edit `.github/workflows/`. `docs/mutation-testing.md` will document the exact `.github/workflows/mutation-testing.yml` snippet for `wlindley` to commit manually post-merge:
- **Schedule**: `cron: "0 10 * * *"` UTC (between `code-review.yml` at 09:00 and `status-page.yml` at 11:00 UTC) + `workflow_dispatch` with `time_budget_minutes` (default `"20"`) and `max_modules` (default `"0"`).
- **Runner & permissions**: `runs-on: ubuntu-latest`, `timeout-minutes: 35`, `permissions: { contents: write }`, `concurrency: { group: mutation-testing, cancel-in-progress: false }`.
- **Steps**: checkout `main` (`fetch-depth: 0`), `setup-python@v5` (`3.12`), install `requirements.txt` + `"cosmic-ray>=8.3,<9"` `"pytest>=8,<9"`, fetch `status-data` into `${RUNNER_TEMP}/status-data`, run `python3 -m mutation_testing run ...`, push via `infra/status-page/push_history.sh`.

---

## 8. CLI Interface (`python3 -m mutation_testing`)

```bash
python3 -m mutation_testing run \
  --repo-dir . \
  --history-dir /tmp/status-data \
  --time-budget-minutes 20 \
  --max-modules 0 \
  --stale-days 14 \
  [--force] \
  [--no-write-history]

python3 -m mutation_testing plan \
  --repo-dir . \
  --history-dir /tmp/status-data \
  [--stale-days 14] [--force] [--json]
```
*(The `plan` subcommand prints the exact prioritized rotation queue & skip reasons without running mutants — handy for debugging and local dry-runs.)*

---

## 9. Boundary Test Matrix (Strict TDD, Zero Mocks)

All fakes live in `*/tests/fakes.py` and subclass their ABC boundaries:
- **`mutation_testing/tests/test_models.py`**: immutability, score calculation (`killed + timeout / total`, `total == 0 -> None`), invalid SHA/negative count rejection, JSON round-trips.
- **`mutation_testing/tests/test_discovery.py`**: package filtering, `__init__.py`/`__main__.py`/0-SLOC exclusion, longest-prefix suite mapping (`tools/issue_agent` vs `tools/run_tests.py` vs package suites), deterministic `test_suite_sha256` invalidation on test edit.
- **`mutation_testing/tests/test_scheduler.py`**: Tier 0 (unmeasured by hotspot rank) → Tier 1 (code/test/tool hash changed) → Tier 2 (stale `age_days * (hotspot_rank + 0.1)` with non-starving `0.0` floor), fresh content-hash skip, `--force` override, `--stale-days` boundary.
- **`mutation_testing/tests/test_cosmic_ray_runner.py`**: TOML config generation, NDJSON `cosmic-ray dump` parsing (`killed`, `survived`, `timeout`, `incompetent` exclusion, diff summary extraction, top-10 deterministic cap), timeout budget cancellation, isolated temp working copy cleanup (using fake `run_cmd` — zero subprocess network or cosmic-ray dependency required in unit tests).
- **`mutation_testing/tests/test_pipeline_and_cli.py`**: end-to-end orchestration with `FakeMutationRunner`, `FakeClock`, `FakeGitReader`, `FakeGitHistoryReader`, and fake monotonic clock verifying time-budget cutoff, partial-module discard preserving prior cache, `--max-modules` cap, deleted-file pruning, `snapshots/mutation/{latest.json,history.jsonl}` persistence, `plan --json`, and `run` CLI exit codes.
- **`mutation_testing/tests/test_typecheck.py`**: `assert_mypy_passes(self, "mutation_testing")`.
- **`status_page/tests/test_code_quality_collector.py`**: graceful `pending` when mutation snapshot absent, graceful `unavailable` when corrupt, full join of `mutationScorePct`/`survivedCount`/`mutationEvaluatedAt` onto Hotspots (including `weaklyTested` triggered by `< 70%` mutation score even when branch coverage >= 80%), compact `code_quality` history point metrics, stale (>48h) mutation snapshot status.
- **`site/src/data/codeQualityValidator.test.ts`**, **`site/src/pages/pages.test.tsx`**, **`site/src/data/contract.test.ts`**, and **`site/tests/test_site.py`**: strict TS validation of `mutation` & optional hotspot fields, legacy-payload backward compatibility, `CodeQualityPage` rendering of Hotspots Mutation Score + age badge + Mutation Testing card (pending & populated with collapsible survivor permalinks), and live Python → TS contract test.
- **Repo-wide gates**: `python3 tools/run_tests.py` (all `REQUIRED_SUITES` including `quality/tests/test_conformance.py`, all mypy suites, and `site/tests/test_site.py`).

---

## 10. Commit Plan (Incremental, <= 200 LOC per commit)
1. Register `mutation_testing` in `quality/contract/layers.json` & `REQUIRED_SUITES` + `mutation_testing` core models & codecs (`models.py` + tests).
2. Discovery & content hashing (`discovery.py` + tests).
3. Staleness × hotspot rotation scheduler (`scheduler.py` + tests).
4. `MutationRunner` ABC & `CosmicRayMutationRunner` adapter (`boundaries/` + tests).
5. Pipeline, snapshot builder, thin CLI, README & mypy gate (`pipeline.py`, `snapshot_builder.py`, `cli.py`, `__init__.py`, `__main__.py`, `README.md` + tests).
6. `status_page` mutation reader, `HotspotEntry` join, & `CodeQualityCollector` integration (+ tests).
7. `site/` TypeScript types, validator, `HotspotsAndCoverageCards` mutation column, `MutationTestingCard`, `CodeQualityPage`, and live contract tests.
8. `docs/mutation-testing.md` nightly workflow setup & status update in `docs/design/issue-64.md`.
