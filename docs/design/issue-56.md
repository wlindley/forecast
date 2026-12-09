# Issue #56: Code Quality (Phase 1b) — `code_quality` Status Page Collector & Dashboard UI

Status: **approved** (2026-12-09; owner confirmed Recommended options 1, 2, 3)

## 1. Goals & Scope

Replace the placeholder `ExternalSnapshotCollector("code_quality", ...)` in `status_page/registry.py` with an in-CI `CodeQualityCollector` and register a dedicated `CodeQualityPage` in `site/src/pages/registry.ts` so the live GitHub Pages status site (`https://wlindley.github.io/forecast/`) displays current code quality metrics, historical trends with tool/config version annotations, module DAG, coverage & suite speed, commit-size hygiene, and Tornhill hotspots.

**In scope:**
1. Minimal `quality/` DAG schema extension (`DagNode` + `DagEdge` on `DagReport`) so `CodeQualityCollector` consumes the full module DAG and layer bands directly from `quality.run_quality_analysis` with zero duplicated AST logic and zero deep imports.
2. `tools/run_tests.py` extension with `--coverage`, `--coverage-json <path>`, and `--json-report <path>` (per-suite runtime, branch coverage combine + JSON export, graceful fallback when `coverage` is absent).
3. In-CI `CodeQualityCollector` (`status_page/collectors/code_quality.py`) + pure analytics helpers + injectable `boundaries/` ABCs for git history and test/coverage execution.
4. Workflow template update (`infra/status-page/status-page.yml` + `infra/status-page/tests/test_workflow.py`) for `fetch-depth: 0` and Python test/coverage dependencies.
5. Static SPA dashboard (`site/src/pages/CodeQualityPage.tsx`, `types.ts`, `validators.ts`, `registry.ts`, `styles.css`, and zero-dependency SVG visualizations) implementing all 5 non-vanity views.
6. Full TDD boundary tests across `quality`, `tools`, `status_page`, `infra/status-page`, and `site` passing all `REQUIRED_SUITES` (including `quality/tests/test_conformance.py` with **zero** new allowlist entries and **zero** edits to `quality/contract/*`).

**Explicitly out of scope:**
- Nightly LLM qualitative evaluation (`code_review` — Phase 2).
- Mutation testing, temporal coupling, cognitive complexity, or diff-coverage gating (Phase 3).
- Direct edits to `.github/workflows/` (template `infra/status-page/status-page.yml` only; owner syncs post-merge).
- Edits to `quality/contract/layers.json` or `quality/contract/allowlist.json`.
- Composite "8.4/10" scores, raw LOC/velocity charts, or mean function length.

---

## 2. Architecture & Strict One-Way Module DAGs

### 2.1 Minimal `quality/` Extension (No Duplicated AST Logic)

`status_page` is allowed to depend only on `quality`'s public entrypoint (`quality/__init__.py`). Extending `quality/schema.py` and `quality/analyzers/dag.py` avoids any duplicated AST parsing:

- Add frozen dataclasses `DagNode(module, path, package, layer_band, is_package, is_entrypoint)` and `DagEdge(source, target, source_package, target_package, cross_package, violation_kinds)` in `quality/schema.py`.
- Add default-empty fields `nodes: tuple[DagNode, ...] = ()` and `edges: tuple[DagEdge, ...] = ()` to `DagReport` (preserving backward compatibility with existing constructors/tests).
- Compute `layer_band` deterministically from `LayerContract`: `band(pkg) = 0` when `allowed_dependencies == ()`, else `1 + max(band(dep) for dep in allowed_dependencies)`.
  - Band 0: `forecast_data`, `infra`, `quality`, `site`, `tools`.
  - Band 1: `forecasting` (`-> forecast_data`), `status_page` (`-> quality`).
- Flag each resolved edge with any matching `ViolationKind` (`import_cycle` when both endpoints belong to the same SCC, `layer_violation`, `deep_import`, `thin_entrypoint`).
- Re-export `DagNode`, `DagEdge` in `quality/__init__.py` (keeping `__all__` concise).

### 2.2 `status_page/` Collector & Boundaries DAG

Every new fake in `status_page/tests/fakes.py` will inherit from a `status_page.boundaries.*` ABC so `quality/tests/test_conformance.py` passes with zero new allowlist entries.

```mermaid
flowchart TD
  REG["registry.py (wires CodeQualityCollector)"] --> CQ["collectors/code_quality.py (CodeQualityCollector)"]
  CQ --> BASE["collectors/base.py"]
  CQ --> MOD["models.py"]
  CQ --> CQMOD["code_quality_models.py (frozen payload/history models & JSON codecs)"]
  CQ --> GITAN["git_metrics.py (pure commit-hygiene, hotspot & diff-coverage calculators)"]
  CQ --> QUAL["quality (public facade: run_quality_analysis, load_allowlist, SCHEMA_VERSION)"]
  CQ --> GITHIST["boundaries/git_history.py (GitHistoryReader ABC + SubprocessGitHistoryReader)"]
  CQ --> TESTRUN["boundaries/test_runner.py (TestSuiteRunner ABC + SubprocessTestSuiteRunner)"]
  GITAN --> CQMOD
  GITHIST --> CQMOD
  TESTRUN --> CQMOD
  CQMOD --> COD["codecs.py"]
```

*(Note: `status_page/cli.py` and `status_page/boundaries/__init__.py` keep their existing allowlisted structure untouched so the strict stale-allowlist ratchet never trips.)*

### 2.3 Recursion Guard (`run_tests.py` ↔ `site/tests` ↔ `status_page build`)

`site/tests/test_site.py` invokes `python3 -m status_page build --repo-dir <repo>` to verify the live Python → TypeScript JSON contract. If `CodeQualityCollector` invokes `tools/run_tests.py`, executing `site/tests` inside `run_tests.py` would recurse infinitely.

**Design:**
- `SubprocessTestSuiteRunner` sets `STATUS_PAGE_SKIP_CODE_QUALITY_TESTS=1` in the subprocess environment when invoking `tools/run_tests.py`.
- `site/tests/test_site.py` also sets `STATUS_PAGE_SKIP_CODE_QUALITY_TESTS=1` when building its contract bundle during `unit-tests` CI (so `unit-tests` does not run all 14 suites twice).
- When `STATUS_PAGE_SKIP_CODE_QUALITY_TESTS=1` is set (or `tools/run_tests.py` is absent in a synthetic temp repo), `CodeQualityCollector` skips nested test execution cleanly and emits `coverage.available = false` (`reason: "skipped (nested test run)"`) and `testSpeed.available = false`, while still running full conformance, git commit-size hygiene, and git hotspot analysis.
- During `status-page.yml` CI (top-level `python3 -m status_page build`), the env var is unset, so `CodeQualityCollector` runs `tools/run_tests.py --coverage --json-report <tmp>` once across all suites (with the inner `site/tests` call fast-exiting its nested test step via the env guard).

### 2.4 Frontend SPA (`site/src/`) DAG

Zero new npm dependencies — charts and DAG use lightweight, accessible inline React SVG bound strictly to `:root` CSS custom properties (preserving `styles.test.ts` WCAG AA contrast and zero raw color literals).

```mermaid
flowchart TD
  PREG["pages/registry.ts"] --> CQP["pages/CodeQualityPage.tsx (layout + section cards)"]
  CQP --> TREND["components/QualityTrendChart.tsx (SVG step/line chart + version markers)"]
  CQP --> DAGV["components/ModuleDagView.tsx (layer-band SVG DAG + violating edges)"]
  CQP --> BARS["components/MetricBars.tsx (coverage bars & suite runtime bars)"]
  CQP --> BADGE["components/StatusBadge.tsx"]
  CQP --> VAL["data/validators.ts (+ parseCodeQualityPayload)"]
  VAL --> TYP["data/types.ts (+ CodeQualityPayload & sub-types)"]
```

---

## 3. Data Contracts (`code_quality.json` & `history.jsonl`)

### 3.1 Tool/Config Version Annotations

To ensure tool or rule-config bumps never masquerade as code quality regressions/improvements:
- `toolVersions`:
  - `qualitySchemaVersion`: `int` (`quality.SCHEMA_VERSION`)
  - `layersConfigHash`: `str` (first 12 hex chars of SHA-256 of canonicalized `quality/contract/layers.json`; intentionally excludes `allowlist.json` so allowlist shrink shows as real quality progress, not a ruler change)
  - `pythonVersion`: `str` (`f"{major}.{minor}"`, e.g. `"3.12"`)
  - `coverageVersion`: `str | null` (installed `coverage.__version__`, or `null` when unavailable)
  - `versionTag`: `str` (`f"q{schema}-py{py}-cov{cov or 'none'}-{layersHash[:8]}"`)

When consecutive history points have different `toolVersionTag` values, the UI trend chart draws a vertical dashed annotation marker labeled with the version transition.

### 3.2 `SectionSnapshot.payload` (`data/sections/code_quality.json`)

```jsonc
{
  "repository": "wlindley/forecast",
  "evaluatedSha": "8a314d6...",
  "toolVersions": {
    "qualitySchemaVersion": 1,
    "layersConfigHash": "a1b2c3d4e5f6",
    "pythonVersion": "3.12",
    "coverageVersion": "7.6.10",
    "versionTag": "q1-py3.12-cov7.6.10-a1b2c3d4"
  },
  "conformance": {
    "passed": true,
    "violationCounts": {
      "import_cycle": 0, "layer_violation": 0, "deep_import": 7,
      "thin_entrypoint": 9, "function_too_long": 3, "mock_import": 0,
      "stray_fake": 17, "fake_missing_boundary": 5, "missing_doc_section": 7
    },
    "allowlistSize": 48,
    "newViolationCount": 0,
    "staleAllowlistCount": 0,
    "maxSlocLimit": 30,
    "totalFunctions": 412,
    "overLimitFunctionCount": 3,
    "topOffenders": [
      { "path": "forecast_data/storage/duckdb_store.py", "symbol": "DuckDbParquetStore.open_query_connection", "line": 950, "sloc": 36 }
    ],
    "moduleDepth": {
      "passThroughCount": 2,
      "medianDepthRatio": 6.32,
      "packageExports": [
        { "package": "quality", "publicExportCount": 14, "hasExplicitAll": true }
      ]
    },
    "testHygiene": {
      "testFileCount": 42,
      "testMethodCount": 280,
      "mockUsageCount": 0,
      "strayFakeCount": 17,
      "fakeMissingBoundaryCount": 5,
      "zeroAssertionTestCount": 4,
      "privateAttrAccessCount": 7
    },
    "docs": {
      "moduleCount": 76,
      "documentedCount": 69,
      "missingUserCount": 7,
      "missingMaintainerCount": 7
    }
  },
  "moduleDag": {
    "packages": [
      { "name": "forecast_data", "layerBand": 0, "moduleCount": 24, "allowedDependencies": [] }
    ],
    "nodes": [
      { "module": "status_page.builder", "path": "status_page/builder.py", "package": "status_page", "layerBand": 1, "isPackage": false, "isEntrypoint": false }
    ],
    "edges": [
      { "source": "forecasting.data_adapter", "target": "forecast_data.models", "sourcePackage": "forecasting", "targetPackage": "forecast_data", "crossPackage": true, "violationKinds": ["deep_import"] }
    ]
  },
  "coverage": {
    "available": true,
    "reason": null,
    "overallBranchCoveragePct": 89.4,
    "totalStatements": 2410,
    "coveredStatements": 2210,
    "totalBranches": 620,
    "coveredBranches": 500,
    "packages": [
      { "package": "quality", "branchCoveragePct": 96.2, "coveredLines": 520, "totalLines": 530, "coveredBranches": 140, "totalBranches": 152 }
    ],
    "diffCoverage": {
      "available": true,
      "reason": null,
      "commitSha": "8a314d6...",
      "commitShortSha": "8a314d6",
      "commitSubject": "Merge pull request #55 ...",
      "isMergeCommit": true,
      "changedExecutableLines": 180,
      "coveredChangedLines": 176,
      "changedBranches": 44,
      "coveredChangedBranches": 41,
      "diffBranchCoveragePct": 96.88
    }
  },
  "testSpeed": {
    "available": true,
    "reason": null,
    "totalTests": 310,
    "totalDurationSeconds": 18.4,
    "allPassed": true,
    "suites": [
      { "startDir": "quality/tests", "testsRun": 48, "durationSeconds": 1.12, "passed": true }
    ]
  },
  "commitHygiene": {
    "windowDays": 7,
    "availableHistoryDays": 45.2,
    "isShallow": false,
    "commitCount": 24,
    "underLimitCount": 23,
    "pctUnderLimit": 95.8,
    "limitLoc": 200,
    "p90Loc": 168,
    "maxLoc": 214
  },
  "hotspots": {
    "windowDays": 45.2,
    "maxWindowDays": 90,
    "halfLifeDays": 14,
    "isShallow": false,
    "totalFilesAnalyzed": 98,
    "entries": [
      {
        "path": "forecast_data/storage/duckdb_store.py",
        "package": "forecast_data",
        "sloc": 480,
        "revisions": 12,
        "weightedRevisions": 5.42,
        "addedLines": 610,
        "deletedLines": 290,
        "relativeChurn": 1.88,
        "hotspotRank": 0.91,
        "branchCoveragePct": 82.5,
        "weaklyTested": false
      }
    ]
  }
}
```

### 3.3 Compact `HistoryPoint` (`snapshots/code_quality/history.jsonl`)

Deduplicated by `pointId = f"{format_iso_utc(generated_at)}-{git.short_sha}-{trigger}"`. Stores compact scalar fields only (~650 bytes/point):
- Metadata: `gitShortSha`, `trigger`, `toolVersionTag`, `layersConfigHash`, `pythonVersion`, `coverageVersion`, `qualitySchemaVersion`
- Conformance & pincers: `allowlistSize`, `newViolationCount`, `staleAllowlistCount`, `cycleCount`, `layerViolationCount`, `deepImportCount`, `thinEntrypointCount`, `overLimitFunctionCount`, `passThroughCount`, `medianDepthRatio`, `mockUsageCount`, `strayFakeCount`, `fakeMissingBoundaryCount`, `zeroAssertionTestCount`, `privateAttrAccessCount`, `documentedModuleCount`, `totalModuleCount`
- Coverage / speed / hygiene: `overallBranchCoveragePct`, `diffBranchCoveragePct`, `totalTests`, `totalTestDurationSeconds`, `commitHygienePctUnder200`, `commitHygieneP90`

### 3.4 Snapshot `status` & `summary` Rules

- `status`: `SectionStatus.OK` when `conformance.passed` is true (even if `coverage` or `testSpeed` is gracefully unavailable, since coverage is report-only in Phase 1b); `SectionStatus.ERROR` if `conformance.passed` is false (new violations or stale allowlist).
- `summary`: concise factual line, e.g. `"Conformance pass · 48 allowlisted · 3 >30 SLOC · 89.4% branch cov"` (or `"coverage n/a"` when unavailable).

---

## 4. Metric Calculation Details & Edge Cases

1. **`tools/run_tests.py --coverage` & `--json-report`**:
   - Adds `duration_seconds: float = 0.0` (wall-clock via injectable monotonic clock) to `SuiteResult`.
   - Adds `--coverage`, `--coverage-json <path>`, and `--json-report <path>`.
   - When `--coverage` is passed: probes `importlib.util.find_spec("coverage")` (injectable in tests). If unavailable, runs suites normally and records `coverage: { available: false, reason: "coverage package not installed" }` without failing. When available, runs each suite with `python -m coverage run --branch --parallel-mode --source=. --omit="*/tests/*,site/node_modules/*,*/__pycache__/*" -m unittest discover ...` using a temp `COVERAGE_FILE`, then `coverage combine` and `coverage json -o <path>`.
   - Per-package branch coverage aggregates `(covered_lines + covered_branches) / (num_statements + num_branches) * 100` (matching `coverage.py` `--branch` semantics) across files mapped to `LayerContract` packages, and preserves per-file branch coverage for hotspot joins.
2. **Per-Merge Diff Branch Coverage**:
   - Locates latest merge commit via `git log --merges -n 1 --format=%H%n%h%n%cI%n%s HEAD`. If found, diffs `M^1..M` (`git diff --unified=0 M^1 M`); if repo has no merge commits but has `HEAD~1`, falls back to `HEAD~1..HEAD` with `isMergeCommit: false`; on single-commit/shallow repos without a parent, marks `available: false`.
   - Parses `@@ -a,b +c,d @@` hunks for changed `.py` files present in `coverage.json`.
   - Computes changed executable lines (`changed ∩ (executed_lines ∪ missing_lines)`) and changed branch arcs (`[from_line, to_line]` where `from_line ∈ changed`).
   - `diffBranchCoveragePct = (covered_changed_lines + covered_changed_branches) / (changed_exec_lines + changed_branches) * 100`, or `null` when denominator is `0` (`reason: "no executable Python lines changed"`).
3. **Commit-Size Hygiene (Rolling 7 Days)**:
   - Queries `git log --no-merges --since=<7d> --format=COMMIT:%H%x09%cI --numstat HEAD` (includes bot commits; `--no-merges` inspects individual commits rather than double-counting merge commits).
   - Excludes `*.md` and lockfiles (`package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, `poetry.lock`, `uv.lock`, `Pipfile.lock`, `Cargo.lock`, `*.lock`) and skips binary `-\t-` entries.
   - Commits touching *only* excluded files are omitted from the code-commit denominator so docs-only commits don't dilute p90.
   - Computes `% <= 200 LOC`, nearest-rank `p90`, and `max`. Handles 0 commits gracefully (`pctUnderLimit: null, p90Loc: null, maxLoc: null`).
4. **Top-15 Hotspots (Tornhill Behavioral Analysis)**:
   - Detects shallow checkout (`git rev-parse --is-shallow-repository`) and oldest reachable commit timestamp to compute `W = min(90.0, available_history_days)`.
   - Queries `git log --no-merges --since=<90d> --format=COMMIT:%H%x09%cI --numstat HEAD` (including `forecast-agent[bot]`), normalizing rename paths (`{old => new}` / `old => new`) to the current path and filtering to existing non-test production files at `HEAD`.
   - Recency-weighted revisions (14-day half-life): $\sum_{c \text{ touching } f} 2^{-\text{age\_days}(c) / 14}$.
   - SLOC: AST/tokenize SLOC for `.py` files (excluding docstrings, comments, blank lines); comment/blank-stripped SLOC for `.ts`/`.tsx`/`.sh`/`.css`.
   - Relative churn: `(added + deleted) / sloc` for files with `sloc > 0`.
   - Hotspot rank: `mid_rank_percentile(weighted_revisions) * mid_rank_percentile(sloc)` where `mid_rank_percentile(x) = (count_less + 0.5 * count_equal) / N`.
   - Joins with per-file `coverage.py` branch coverage (`branchCoveragePct: float | null`), sorts descending by `(hotspot_rank, weighted_revisions, sloc, path)`, takes Top 15, and sets `weaklyTested = (branchCoveragePct is not None and branchCoveragePct < 80.0 and hotspotRank >= 0.5)`.

---

## 5. Workflow Alignment (`.github/workflows/status-page.yml`)

In alignment with `#51` PR 4 (which deletes the redundant `infra/status-page/status-page.yml` template and validates `.github/workflows/status-page.yml` directly), PR #57 does **not** edit `infra/status-page/status-page.yml` or add template-only assertions to `infra/status-page/tests/test_workflow.py`.
- `coverage>=7.6,<8` is pinned in root `requirements.txt`.
- `wlindley` will apply `fetch-depth: 0` (under `actions/checkout@v4`) and `pip install -r requirements.txt` directly to `.github/workflows/status-page.yml` by hand.
- Until then, `CodeQualityCollector` degrades gracefully (marking shallow history and unavailable coverage/diff-coverage without failing the build).

---

## 6. Static SPA Dashboard (`site/src/pages/CodeQualityPage.tsx`)

Registered in `site/src/pages/registry.ts` as `{ sectionId: "code_quality", Component: CodeQualityPage }`. Renders 5 non-vanity views (explicitly **no** composite score, **no** raw LOC/velocity chart, **no** mean function length):

1. **Conformance & Allowlist Trends**:
   - Step/trend SVG charts over `snapshot.history` for Allowlist Size, `>30 SLOC` Functions, and Structural/Hygiene Violations — with vertical dashed markers whenever `toolVersionTag` changes between points.
   - Violation breakdown pills by `ViolationKind` (nonzero highlighted) + Top-10 `>30 SLOC` Function Offenders table (`path:line` linked to GitHub blob at `evaluatedSha`, symbol, SLOC).
2. **Function Size vs. Module Depth Card (Shallow-ification Defense)**:
   - Side-by-side KPI pair: `>30 SLOC` function tail count next to Pass-Through Function count and Median Module Depth Ratio (`LLOC / Σ(1 + params)`), plus compact per-package `__all__` / public export table and Test Hygiene Pincer strip (mocks, stray fakes, missing-boundary fakes, zero-assertion tests, `obj._private` accesses).
3. **Module DAG View**:
   - Layer-band SVG visualization placing packages in horizontal bands (`Band 0` foundations at bottom, `Band 1` higher layers above) with clean cross-package edges vs. violating/deep-import edges highlighted in `var(--err)` red, paired with a compact violating-edges table showing exact `source -> target` module pairs and violation kinds.
4. **Top-15 Hotspots Table**:
   - Window/shallow banner (e.g., `"90d window (14d half-life)"` or warning pill when `isShallow`).
   - Columns: File (`<a href="https://github.com/{repo}/blob/{sha}/{path}">`), Package, Weighted Revisions, Relative Churn, SLOC, Hotspot Rank, Branch Coverage.
   - Rows where `weaklyTested` is true get a subtle `var(--err-bg)` highlight and `"Hot & weakly tested"` badge.
5. **Coverage, Test Speed & Commit Hygiene**:
   - Per-package horizontal branch coverage bars + Latest Merge Diff Branch Coverage indicator card (showing commit short SHA, subject, covered/total lines & branches, or clean `"Unavailable — <reason>"` state).
   - Suite Runtime Breakdown horizontal bar/table (suite, test count, duration seconds, pass/fail badge).
   - Rolling 7-day Commit-Size Hygiene card (`% <= 200 LOC`, p90, max commit size, commit count, report-only badge).

---

## 7. Boundary Tests Plan (TDD, Zero Mocks)

| Package / Area | Test File | Key Boundary Cases |
|---|---|---|
| `quality` | `quality/tests/test_dag.py`, `test_schema.py` | `DagNode` layer bands (0, 1, 2); clean vs `layer_violation` / `deep_import` / `thin_entrypoint` / `import_cycle` edge tagging; `DagReport` JSON round-trip & defaults. |
| `tools` | `tools/tests/test_run_tests.py` | `--coverage` command wrapping (`--branch --parallel-mode`), `combine` + `json` sequence, graceful fallback when `coverage` missing, `--json-report` output with per-suite `durationSeconds`. |
| `status_page` | `status_page/tests/test_git_metrics.py` | 14-day half-life decay exact math; mid-rank percentile & hotspot ranking; bot commit inclusion; rename normalization; `*.md`/lockfile exclusion & p90/max; shallow checkout window clamping; unified diff hunk parsing & diff branch coverage (lines + branches, 0 Python changes). |
| `status_page` | `status_page/tests/test_code_quality_collector.py`, `test_boundaries.py`, `test_registry.py` | Full collector with hand-written `boundaries/` fakes (`FakeGitHistoryReader`, `FakeTestSuiteRunner`); coverage available vs unavailable vs nested skip; `toolVersions` & `layersConfigHash`; `HistoryPoint` deduplication & `SiteBuilder` integration; registry wires `code_quality` as `in_ci`; `mypy` passes. |
| `infra/status-page` | `infra/status-page/tests/test_workflow.py` | Asserts `fetch-depth: 0` and `pip install -r requirements.txt` before `status_page build`; end-to-end build/validate/push test still passes cleanly. |
| `site` | `site/src/data/types.test.ts`, `contract.test.ts`, `pages/pages.test.tsx`, `styles.test.ts` | Runtime validator acceptance & rejection for `parseCodeQualityPayload`; live Python → TS contract test validates `code_quality` payload; `CodeQualityPage` SSR renders all 5 views, version markers, red violating edges, GitHub blob links, weakly-tested highlight, and graceful unavailable/shallow states; `styles.test.ts` WCAG AA & `:root`-only tokens pass. |

---

## 8. Incremental Delivery Plan (Commits ≤ 200 LOC)

After approval, implement on branch `issue-56-code-quality-collector`:
1. `docs/design/issue-56.md` (marked approved) + `quality` `DagNode`/`DagEdge` extension + tests.
2. `tools/run_tests.py` `--coverage` + `--json-report` + per-suite duration + tests.
3. `status_page/code_quality_models.py` + `status_page/boundaries/{git_history,test_runner}.py` + boundary tests.
4. `status_page/git_metrics.py` (commit hygiene, Tornhill hotspots, diff branch coverage) + unit tests.
5. `status_page/collectors/code_quality.py` + `status_page/registry.py` wiring + collector/registry tests.
6. `requirements.txt` (`coverage`) + `infra/status-page/status-page.yml` + `infra/status-page/tests/test_workflow.py`.
7. `site/src/data/{types,validators}.ts` + `types.test.ts` + `contract.test.ts` + `site/tests/test_site.py` recursion guard.
8. `site/src/components/{QualityTrendChart,ModuleDagView,MetricBars}.tsx` + `site/src/pages/CodeQualityPage.tsx` + `registry.ts` + `styles.css` + `pages.test.tsx`.

---

## 9. Confirmed Design Choices & `#51` Alignment

1. **Hotspot file scope**: All non-test production code files (`.py`, `.ts`, `.tsx`, `.sh`, `.css` — excluding tests, `*.md`, lockfiles, JSON/YAML/templates) where Python files join with `coverage.py` branch coverage and non-Python files display `—`.
2. **`coverage` dependency placement**: Add `coverage>=7.6,<8` to root `requirements.txt`; workflow updates (`fetch-depth: 0` + `pip install -r requirements.txt`) are applied directly to `.github/workflows/status-page.yml` by `wlindley` rather than editing the retiring `infra/status-page/status-page.yml` template.
3. **Hotspot "weakly tested" highlight threshold**: Highlight Top-15 rows as *"hot, large, and weakly tested"* when `branchCoveragePct < 80%` and `hotspotRank >= 0.5`.
4. **`forecast_common` reuse & DAG/coverage handling**: `status_page` code-quality modules and `tools/run_tests.py` reuse `forecast_common.{clock,files,subprocess_util,validation,testing}`. `LayerContract.layer_bands()` is single-sourced in `quality/contract.py`, `CodeQualityCollector` includes top-level Python packages (including `forecast_common` both before and after `#51` registers it in `layers.json`) in per-package coverage bars, and `ModuleDagView` dynamically scales width and edge routing across 3+ layer bands.
