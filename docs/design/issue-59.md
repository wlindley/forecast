# Issue #59: Code Quality (Phase 2) — Anchored Qualitative LLM Code Review (`code_review` Section)

Status: **approved** (implementing with owner feedback)

## 1. Goals, Core Invariants & Scope

Build an **advisory, anchored qualitative LLM code-review pipeline** that runs nightly on `main` via headless `agy` on the self-hosted `agents-vm` runner, publishes a `code_review` snapshot + compact history + persistent evaluation cache to the `status-data` orphan branch, and renders a dedicated `CodeReviewPage` in the GitHub Pages static SPA (`site/`).

### Non-Negotiable Invariants
- **Strictly advisory**: never gates PRs or merges, and is never injected into `issue-agent` worker prompts (prevents Goodhart gaming such as docstring bloat).
- **No composite score**: never compute or display a headline decimal like `"8.4/10"`. Display ordinal 1–5 behavioral anchor labels per dimension, level distributions, paired deterministic proxies, and verbatim grounded evidence.
- **No PR-time LLM evaluation**: runs exclusively on `main` (keeps untrusted PR code off the privileged `agents-vm` runner).
- **Cross-family judge**: defaults to Claude Opus first, then Claude Sonnet, with Gemini 4 Neon Medium as final fallback (`["claude-opus-5-5-medium", "claude-sonnet-5-5-medium", "gemini-4-neon-medium"]`), recording the exact `model_id` on every evaluation row.
- **Claude quota ceiling (< 75% used)**: queries live quota via `agy usage --json` before each unit evaluation (`--max-claude-quota-pct 75.0` default) and pauses further LLM calls whenever Claude weekly or 5-hour usage reaches the ceiling, paired with estimated USD spend telemetry (`--monthly-budget-usd` fallback safety net).
- **Deterministic proxies hidden from judge**: deterministic metrics (`depth_ratio`, `hotspot_rank`, `branch_coverage`, `test_hygiene`, etc.) are computed independently and attached *after* LLM scoring so the status page provides an independent proxy-vs-LLM cross-check.
- **Zero new allowlist entries**: all new code passes `quality/tests/test_conformance.py`, `mypy`, and `site/tests/test_site.py` cleanly.

### Explicitly Out of Scope (Deferred to Phase 3)
- PR-time pairwise LLM reviews.
- 12-exemplar manual QWK calibration harness or `.quality-ack` fingerprint system.
- Mutation testing, temporal coupling, cognitive complexity, and Tidy-First issue-link queue.
- Direct edits to `.github/workflows/` or redundant workflow templates under `infra/`.

---

## 2. Architecture & Strict One-Way Module DAGs

### 2.1 Package Placement & `quality/contract/layers.json`

Add a new stdlib-only top-level package **`code_review/`** registered at **Band 2** in `quality/contract/layers.json`:

```json
{
  "name": "code_review",
  "root": "code_review",
  "importRoots": ["code_review"],
  "allowedDependencies": ["forecast_common", "quality", "status_page"],
  "publicEntrypoints": ["code_review"],
  "entrypoints": ["code_review/cli.py", "code_review/__main__.py"]
}
```

**Why top-level `code_review/` instead of a subpackage inside `quality/`?**
- `status_page` already depends on `quality` (`Band 1 -> Band 0`). Placing the review pipeline inside `quality/` would make reusing `status_page`'s `FileSystemHistoryStore`, `SectionSnapshot`, `HistoryPoint`, `SubprocessGitReader`, `SubprocessGitHistoryReader`, and `compute_hotspots` impossible without creating a `quality <-> status_page` dependency cycle.
- At Band 2, `quality/` remains a pure, fast Band-0 deterministic conformance analyzer; `status_page/` remains Band 1 and consumes `code_review` solely via `ExternalSnapshotCollector` (zero dependency on `code_review`); and `code_review/` composes `forecast_common`, `quality`, and `status_page` strictly through their public facades (`__init__.py`) with **zero deep imports**.
- `site/src/components/ModuleDagView.tsx` already dynamically lays out 3+ layer bands (Band 0, Band 1, Band 2).

**Minimal public facade additions (zero deep imports, zero allowlist entries):**
- `quality/__init__.py`: re-export `DiscoveredFile`, `DiscoveredRepo`, `FunctionOffender`, `ModuleDepthMetric`, `discover_repo`.
- `status_page/__init__.py`: re-export `FileSystemHistoryStore`, `GitHistoryReader`, `GitMetadata`, `GitReader`, `HistoryPoint`, `HistoryStore`, `HotspotEntry`, `HotspotsSummary`, `SectionCategory`, `SectionSnapshot`, `SectionStatus`, `SubprocessGitHistoryReader`, `SubprocessGitReader`, `canonical_json`, `compute_hotspots`, `count_production_sloc`.
- `tools/run_tests.py`: add `"code_review/tests"` to `REQUIRED_SUITES`.

### 2.2 Internal `code_review/` Module DAG (Strictly One-Way)

```mermaid
flowchart TD
  MAIN["__main__.py"] --> CLI["cli.py (thin CLI entrypoint)"]
  CLI --> FACADE["__init__.py (public facade)"]
  FACADE --> PIPE["pipeline.py (nightly orchestrator)"]
  FACADE --> RUB["rubrics.py (+ rubrics/rubric_v1.json)"]
  FACADE --> MOD["models.py (frozen domain models & codecs)"]
  FACADE --> BND["boundaries/__init__.py"]
  BND --> JDG["boundaries/judge.py (JudgeRunner ABC, AgyJudgeRunner, FallbackJudgeRunner)"]
  PIPE --> BND
  PIPE --> CACHE["cache.py (cache.json, 30d audits, monthly spend)"]
  PIPE --> CTX["context_extractor.py (AST callers, test matcher, public API surface, proxies)"]
  PIPE --> PRM["prompts.py (Call A/B/retry prompts & strict JSON schemas)"]
  PIPE --> VAL["validator.py (deterministic quote grounding validator)"]
  PIPE --> PRC["pricing.py (per-model USD estimator)"]
  PIPE --> RUB
  PIPE --> MOD
  PIPE --> QUAL["quality (public facade)"]
  PIPE --> SP["status_page (public facade)"]
  CACHE --> MOD
  CTX --> MOD
  CTX --> QUAL
  CTX --> SP
  PRM --> RUB
  PRM --> MOD
  PRM --> CTX
  VAL --> MOD
  RUB --> MOD
  JDG --> FC["forecast_common"]
  CACHE --> FC
  MOD --> FC
```

*(Note: `cli.py` imports only from `code_review`, `forecast_common`, and `status_page` public facades so `thin_entrypoint` passes with zero allowlist entries. Every fake in `code_review/tests/fakes.py` subclasses `JudgeRunner`, `Clock`, `GitReader`, `GitHistoryReader`, or `HistoryStore` so `fake_missing_boundary` stays at zero.)*

### 2.3 `status_page/` & `site/` Integration DAG

```mermaid
flowchart TD
  SREG["status_page/registry.py (+ ExternalSnapshotCollector 'code_review', 48h freshness)"] --> EXT["status_page/collectors/external.py"]
  PREG["site/src/pages/registry.ts"] --> CRP["site/src/pages/CodeReviewPage.tsx"]
  CRP --> CRV["site/src/components/CodeReviewViews.tsx (Heatmap, Distributions, Drill-Down, Judge Health)"]
  CRV --> TREND["site/src/components/QualityTrendChart.tsx (shared SVG chart w/ version markers & ordinal Y-axis)"]
  CRV --> LINK["site/src/components/HotspotsAndCoverageCards.tsx (githubBlobUrl)"]
  CRP --> BADGE["site/src/components/StatusBadge.tsx"]
  CRP --> VAL["site/src/data/validators.ts (+ parseCodeReviewPayload)"]
  VAL --> CRVAL["site/src/data/codeReviewValidator.ts"]
  CRVAL --> TYP["site/src/data/types.ts (+ CodeReviewPayload & sub-types)"]
```

---

## 3. Versioned BARS Rubrics (`code_review/rubrics/rubric_v1.json`)

Stored in-repo as structured JSON with explicit semantic version (`"1.0.0"`), canonical SHA-256 hash pinned in `code_review/rubrics.py` and verified by `test_rubrics.py` (any rubric wording edit fails tests until `rubricVersion` and the pinned hash are intentionally updated).

Each dimension defines concrete behavioral anchors at **levels 1, 3, and 5** (levels 2 and 4 = *"Between 1 and 3"* / *"Between 3 and 5"*), concise ordinal labels (displayed in heatmap cells — never decimals), and explicit anti-verbosity rules (*"verbosity, comment length, and extra indirection are not quality"*).

| ID | Dimension & Authority | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `d1_module_depth` | **D1 — Module Depth & Information Hiding** *(Ousterhout)* | **Shallow** | **Thin** | **Adequate** | **Solid** | **Deep** |
| `d2_cohesion_stamina` | **D2 — Cohesion, Change Locality & Design Stamina** *(Beck / Fowler)* | **Tangled** | **Fragmented** | **Cohesive** | **Clean** | **Enduring** |
| `d3_test_discipline` | **D3 — Test Meaningfulness & Boundary Discipline** *(Feathers / GEMINI.md)* | **Brittle** | **Coupled** | **Behavioral** | **Resilient** | **Exemplary** |
| `d4_interface_ergonomics` | **D4 — Interface Ergonomics & Invalid-State Prevention** *(Hyrum / GEMINI.md)* | **Stringly** | **Permissive** | **Typed** | **Ergonomic** | **Type-Safe** |

**Level 1 / 3 / 5 Anchor Summaries:**
- **D1**: `1 (Shallow)` pass-through wrappers, leaked DuckDB rows/raw dicts, temporal decomposition, or hidden caller ordering constraints; `3 (Adequate)` clear boundary with minor leaks or thin wrappers; `5 (Deep)` narrow public interface concealing substantial implementation complexity with zero storage/transport leakage.
- **D2**: `1 (Tangled)` duplicated domain rules across files, stored derived state, or growing `if/elif` type-tag ladders; `3 (Cohesive)` mostly localized responsibilities with minor duplication or procedural branching; `5 (Enduring)` single source of truth, derived values computed via properties, clean polymorphic or table-driven extension.
- **D3**: `1 (Brittle)` tests mirror implementation internals, access private attributes, assert trivial plumbing, or use over-specified stubs; `3 (Behavioral)` tests public contracts with boundary fakes with occasional structure-sensitive assertions; `5 (Exemplary)` single-behavior domain-named tests exclusively through public APIs with boundary-only fakes, insensitive to internal refactors.
- **D4**: `1 (Stringly)` raw dicts/magic strings, spreading `Optional` fields, missing entry validation, multiple conflicting ways per operation; `3 (Typed)` typed primary paths with minor loosely-typed pockets or awkward defaults; `5 (Type-Safe)` frozen dataclasses/enums/value objects make invalid states unrepresentable, strict entry-boundary validation, one clear way per operation.

---

## 4. Evaluation Pipeline & Anti-Drift Controls

### 4.1 Unit Discovery, AST Caller Extraction & Test Matching
- **Eligible units**: every production Python module from `quality.discover_repo` with `count_production_sloc(path) > 50` (currently **68 modules** in `wlindley/forecast` → full initial backfill in ~9 nights at 8 units/night, then 0–5 changed modules/night).
- **AST External Caller Excerpt Extractor (Call A — D1/D4)**:
  - Uses `QualityReport.dag.edges` to identify all production modules importing the target module (plus imports through the target's package `__init__.py` referencing symbols defined in the target module).
  - Parses each importer via `ast`, locates `Call` / `Attribute` / `Name` usages of imported target symbols, and extracts compact line-numbered excerpts (`±2` lines per call site), deterministically sorted by `(caller_path, line)` and bounded (max 12 call sites / 160 lines total).
  - Computes `callers_hash = sha256(canonical_callers_text)[:16]`.
- **Test Matcher & Public API Surface Extractor (Call B — D3)**:
  - Matches corresponding test file(s) in the same package's `tests/` directory via (1) direct stem match (`test_<stem>.py` / `test_<stem>_*.py`), falling back to (2) AST import match of the target module's dotted name or public symbols (excluding `test_typecheck.py` / `test_conformance.py`).
  - Extracts the production module's **public API surface** (`__all__`, public class/method signatures, dataclass fields, public function signatures, and docstrings — omitting private implementation bodies) so Call B judges tests against the public interface without implementation bias.
  - If no test file matches, Call B is skipped (0 tokens spent) and D3 is recorded as `level: null, anchorLabel: "Untested"`.

### 4.2 Two Focused Calls per Unit & `JudgeRunner` Boundary
- **Call A (Structure — D1, D2, D4)**: receives line-numbered module source (`L<n>: ...`) + AST caller excerpts + BARS anchors for D1/D2/D4.
- **Call B (Tests — D3)**: receives line-numbered test file(s) + production public API surface + BARS anchors for D3.
- **Strict isolation**: `AgyJudgeRunner` invokes:
  ```
  agy -p <prompt> --output-format json --json-schema <tmp_schema.json> \
      --disable-slash-commands --print-timeout <timeout_s>s --model <model_id>
  ```
  with `cwd` set to an empty temporary directory and **without** `--dangerously-skip-permissions`. All required context is embedded inline in the prompt.
- **Response parsing**: reads `structured_output` from `agy`'s JSON envelope (falling back to parsing JSON from `response` if needed), extracts `usage` (`input_tokens`, `output_tokens`), and classifies quota errors (`"quota"` / `"RESOURCE_EXHAUSTED"`).
- **Cross-family model policy (`FallbackJudgeRunner`)**: tries the configured model chain in order, skips quota-exhausted models for the rest of the run, and records the exact `model_id` that succeeded on every evaluation row.

### 4.3 Evidence-Before-Score & Quote Grounding Validator
- Both JSON schemas require `"findings"` *before* `"level"` for each dimension (`maxItems: 3` per dimension; `level` integer `1..5`; each finding has `path`, `startLine`, `endLine`, `quote`, `claim`, `polarity` in `{"strength", "concern"}`).
- **Deterministic stdlib Quote Grounding Validator (`code_review/validator.py`)**:
  1. Verifies `path` is in the allowed file set for that call (target module or extracted caller files for Call A; matched test file or target module for Call B).
  2. Verifies `1 <= startLine <= endLine <= len(file_lines)`.
  3. Extracts `file_lines[startLine - 1 : endLine]` and checks that `quote` matches the actual text (normalizing only trailing whitespace and uniform leading indentation across lines — zero fuzzy matching).
- **Retry & Drop Policy**:
  - If any citation fails validation on attempt 1, issue **at most 1 retry** listing the exact grounding errors and requesting corrected citations from the provided source.
  - After the retry, drop any still-ungrounded citations (retaining all grounded findings) and increment `(grounded_citations, total_citations)` in Judge-Health telemetry.

### 4.4 Content-Hash Cache, Hotspot Ordering, Flip-Rate Audit & Budget Cap
- **Cache key**: exact 5-tuple `(unit_hash, callers_hash, rubric_version, prompt_hash, model_id)` where:
  - `unit_hash` = `sha256(module_bytes + b"\0" + matched_test_bytes)[:16]` (changes to either the module or its tests invalidate cache cleanly).
  - `callers_hash` = `sha256(canonical_caller_excerpts)[:16]`.
  - `rubric_version` = semantic version from `rubric_v1.json` (e.g. `"1.0.0"`).
  - `prompt_hash` = `sha256(prompt_templates + json_schemas)[:12]`.
  - `model_id` = active primary model slug.
- **Persistent state (`snapshots/code_review/cache.json`)**: stored inside `--history-dir` and persisted to `status-data` automatically by `infra/status-page/push_history.sh` (via `status_page merge-history`).
  - Cached entries retain their original `evaluatedSha` so GitHub blob permalinks (`#L<start>-L<end>`) always point to the exact commit whose line numbers were verified and never rot!
  - Cached entries refresh their `proxies` (deterministic metrics) on each run without re-running the LLM.
- **Nightly selection**:
  1. Partition eligible modules into cache hits vs cache misses.
  2. Sort cache misses by descending `(hotspot_rank, sloc, path)` using `status_page.compute_hotspots(..., limit=10_000)` and evaluate up to `--max-units` (default `8`).
  3. Select `--audit-units` (default `1`) random **unchanged cache-hit unit** (via injectable RNG for deterministic tests), run it bypassing cache, and compare audit levels against cached levels. Any dimension shift `|audit - cached| >= 1` counts as a flip in rolling 30-day `AuditRecord` history (target `<= 10%`). The published module row **retains the cached evaluation** so the audit check never introduces churn on unchanged code.
- **Hard monthly `$` budget cap**:
  - `pricing.py` estimates API-equivalent USD from `(model_id, input_tokens, output_tokens)` and appends a `SpendEntry` to `cache.json`.
  - Before each unit evaluation (normal or audit), if current UTC calendar-month `monthly_spend_usd >= monthly_budget_usd` (default `$25.00`, configurable via `--monthly-budget-usd`), stop making LLM calls, set `budgetCapped: true`, and still emit the valid snapshot from cached + completed evaluations.

---

## 5. Data Contracts (`code_review.json` & `history.jsonl`)

### 5.1 `SectionSnapshot.payload` (`snapshots/code_review/latest.json` → `data/sections/code_review.json`)

```jsonc
{
  "repository": "wlindley/forecast",
  "evaluatedSha": "170090b...",
  "rubricVersion": "1.0.0",
  "rubricHash": "a1b2c3d4e5f6",
  "activeModelId": "claude-sonnet-5-5-medium",
  "versionTag": "r1.0.0@claude-sonnet-5-5-medium",
  "coverage": {
    "eligibleModuleCount": 68,
    "evaluatedModuleCount": 68,
    "pendingModuleCount": 0
  },
  "dimensions": [
    {
      "id": "d1_module_depth",
      "shortLabel": "D1 · Module Depth",
      "title": "Module Depth & Information Hiding",
      "authority": "Ousterhout",
      "anchorLabels": { "1": "Shallow", "2": "Thin", "3": "Adequate", "4": "Solid", "5": "Deep" },
      "anchorDescriptions": { "1": "...", "3": "...", "5": "..." },
      "distribution": { "1": 2, "2": 6, "3": 20, "4": 25, "5": 15 },
      "distributionDelta30d": { "1": -1, "2": 0, "3": 1, "4": 0, "5": 0 },
      "medianLevel": 4,
      "medianLabel": "Solid",
      "medianDelta30d": 0
    }
  ],
  "modules": [
    {
      "path": "forecast_data/storage/duckdb_store.py",
      "package": "forecast_data",
      "evaluatedSha": "170090b...",
      "evaluatedAt": "2026-12-10T09:00:00Z",
      "modelId": "claude-sonnet-5-5-medium",
      "rubricVersion": "1.0.0",
      "hotspotRank": 0.91,
      "sloc": 905,
      "scores": {
        "d1_module_depth": {
          "level": 3,
          "anchorLabel": "Adequate",
          "findings": [
            {
              "path": "forecast_data/storage/duckdb_store.py",
              "startLine": 120,
              "endLine": 128,
              "quote": "...",
              "claim": "...",
              "polarity": "concern"
            }
          ]
        },
        "d2_cohesion_stamina": { "level": 3, "anchorLabel": "Cohesive", "findings": [] },
        "d3_test_discipline": { "level": 4, "anchorLabel": "Resilient", "findings": [] },
        "d4_interface_ergonomics": { "level": 4, "anchorLabel": "Ergonomic", "findings": [] }
      },
      "proxies": {
        "d1": { "depthRatio": 11.4, "publicSymbolCount": 8, "passThroughCount": 0, "boundaryViolationCount": 1 },
        "d2": { "sloc": 905, "hotspotRank": 0.91, "weightedRevisions": 5.4, "relativeChurn": 1.88, "overLimitFunctionCount": 1 },
        "d3": { "testPath": "forecast_data/tests/test_duckdb_store.py", "testMethodCount": 18, "branchCoveragePct": 82.5, "testHygieneViolationCount": 0, "zeroAssertionTestCount": 0, "privateAttrAccessCount": 0 },
        "d4": { "publicSignatureWeight": 24, "frozenDataclassCount": 2, "enumCount": 0, "typedPublicRatio": 1.0, "hasExplicitAll": false }
      }
    }
  ],
  "judgeHealth": {
    "activeModelId": "claude-sonnet-5-5-medium",
    "rubricVersion": "1.0.0",
    "rubricHash": "a1b2c3d4e5f6",
    "citationGroundingPct": 96.4,
    "groundedCitations": 108,
    "totalCitations": 112,
    "flipRate30dPct": 6.7,
    "auditComparisons30d": 30,
    "cacheHitRatePct": 88.2,
    "cacheHits": 60,
    "cacheMisses": 8,
    "monthlySpendUsd": 4.18,
    "monthlyBudgetUsd": 25.0,
    "budgetCapped": false
  }
}
```

*(Opportunistically joins `proxies.d3.branchCoveragePct` from `snapshots/code_quality/latest.json` hotspots when available, otherwise `null` — avoiding running the full test suite inside the nightly LLM review job.)*

### 5.2 Compact `HistoryPoint` (`snapshots/code_review/history.jsonl`)

Deduplicated by `pointId = f"{format_iso_utc(generated_at)}-{git.short_sha}-review"`:
- Metadata: `gitShortSha`, `rubricVersion`, `modelId`, `versionTag` (triggers vertical version markers whenever `rubricVersion` or `modelId` changes).
- Coverage: `eligibleModuleCount`, `evaluatedModuleCount`.
- Per-dimension medians & level counts: `d1Median`..`d4Median` (`int | null`) and `d1Dist`..`d4Dist` (`[c1, c2, c3, c4, c5]` for exact `Δ30d` calculation).
- Judge telemetry: `citationGroundingPct`, `flipRate30dPct`, `cacheHitRatePct`, `monthlySpendUsd`.

---

## 6. Status Page Wiring & Static SPA (`site/src/pages/CodeReviewPage.tsx`)

1. **`status_page/registry.py`**: register `ExternalSnapshotCollector("code_review", SectionCategory.QUALITY, "Qualitative Code Review", ..., freshness_max_age_seconds=48 * 3600)` immediately after `CodeQualityCollector`.
2. **`site/src/data/types.ts` + `codeReviewValidator.ts`**: strict runtime validator `parseCodeReviewPayload` exported from `validators.ts`, verified by `codeReviewValidator.test.ts` and `contract.test.ts`.
3. **`site/src/pages/CodeReviewPage.tsx`** (registered in `site/src/pages/registry.ts`, zero new npm deps, `:root` WCAG AA light-mode tokens only):
   - Gracefully handles `awaitingFirstSnapshot` / `pending` state prior to the first nightly run.
   - **View 1 — Dimension Distribution Strips + Median Trends**: 4 dimension cards displaying 1–5 level count bars with `Δ30d` badges alongside ordinal 1–5 median trend SVG charts (reusing `QualityTrendChart` extended with optional `versionKey` and fixed ordinal Y-axis ticks) with vertical dashed markers on `rubricVersion` or `modelId` transitions.
   - **View 2 — Module × Dimension Heatmap**: rows sorted by hotspot priority (`hotspotRank`, `sloc`, `path`); cells display **anchor labels** (*"Deep"*, *"Adequate"*, *"Shallow"*, *"Untested"*) with WCAG AA semantic pills (`--ok`, `--accent`, `--warn`, `--err`) — never decimals. Clicking a row selects that module in the drill-down card.
   - **View 3 — Module Drill-Down Card**: defaults to the top hotspot module (SSR-friendly + interactive selection). Displays all 4 dimension levels with full behavioral anchor descriptions, **paired deterministic proxies alongside each LLM dimension**, and top 3 grounded findings with **GitHub blob permalinks at `module.evaluatedSha`** (`https://github.com/{repo}/blob/{evaluatedSha}/{finding.path}#L{startLine}-L{endLine}`).
   - **View 4 — Judge-Health Footer**: active `model_id`, `rubric_version` + hash, citation grounding %, 30-day flip rate (with `<= 10%` target badge), cache hit rate, and monthly estimated `$` spend vs cap.

---

## 7. Nightly Workflow Documentation (`docs/code-review.md`)

Consistent with `#51` Q1, this change creates **no** duplicate template YAML under `infra/` and makes **no** edits to `.github/workflows/`. Instead, `docs/code-review.md` documents the exact `.github/workflows/code-review.yml` snippet for `wlindley` to commit manually post-merge:
- Triggers: `schedule` (`0 9 * * *` UTC — 2h before `status-page.yml` at 11:00 UTC) + `workflow_dispatch`.
- Runner & concurrency: `runs-on: [self-hosted, forecast-agent]`, `concurrency: { group: issue-agent, cancel-in-progress: false }`.
- Security: `main`-only checkout (`ref: main`, `fetch-depth: 0`), never `pull_request*`, `permissions: { contents: write }`.
- Steps: put `$HOME/.local/bin` on `GITHUB_PATH`, fetch existing `status-data` branch into `${RUNNER_TEMP}/status-data`, run `python3 -m code_review run --repo-dir . --history-dir "${RUNNER_TEMP}/status-data"`, and publish via `bash infra/status-page/push_history.sh`.

---

## 8. Boundary Tests Plan (TDD, Zero Mocks)

| Package / Area | Test File | Key Boundary Cases |
|---|---|---|
| `code_review` | `code_review/tests/test_rubrics.py` | Semver validation, canonical SHA-256 hash pin enforcement, anchor labels/descriptions 1..5, immutability. |
| `code_review` | `code_review/tests/test_context_extractor.py` | `>50 SLOC` eligibility filter, AST external caller excerpt extraction (direct & package-facade imports, deterministic cap & `callers_hash`), test file matching (stem + AST import fallback + missing test), public API surface extraction (private bodies stripped), deterministic proxy isolation. |
| `code_review` | `code_review/tests/test_validator.py` | Exact quote match, indentation-normalized multiline match, line-range out-of-bounds, mismatched quote text, disallowed/traversal path rejection, max-3 findings cap, grounding count telemetry. |
| `code_review` | `code_review/tests/test_boundaries.py` | `AgyJudgeRunner` with hand-written `FakeCommandRunner` (`structured_output` envelope, `response` JSON fallback, `--json-schema` + `--disable-slash-commands` + isolated `cwd`, timeout, missing `agy`, quota error classification); `FallbackJudgeRunner` chain ordering, quota skip, non-quota stop, exact `model_id` attribution. |
| `code_review` | `code_review/tests/test_pipeline.py` | End-to-end orchestration with `FakeJudgeRunner` (`boundaries/judge.py` ABC subclass), `FakeClock`, `FakeGitReader`, `FakeGitHistoryReader`: cache hit zero-noise + preserved `evaluatedSha`, hotspot-ordered miss capping (`--max-units`), quote grounding 1-retry & drop, 1 random audit unit & 30-day flip-rate calculation (without mutating published scores), hard monthly USD budget cap stop, `Δ30d` distribution/median calculation, CLI `run` & `rubric-info`. |
| `code_review` | `code_review/tests/test_typecheck.py` | `assert_mypy_passes` across `code_review/`. |
| `status_page` | `status_page/tests/test_registry.py`, `test_builder.py` | `code_review` registered as `ExternalSnapshotCollector` (`SectionCategory.QUALITY`, 48h freshness); `SiteBuilder` emits pending or live snapshot cleanly. |
| `quality` | `quality/tests/test_conformance.py` | Passes with `code_review` in `layers.json` and **zero** new allowlist entries. |
| `site` | `codeReviewValidator.test.ts`, `contract.test.ts`, `pages.test.tsx`, `styles.test.ts` | Validator accept/reject cases; Python-emitted `code_review` JSON contract check; SSR tests for pending state, anchor-label heatmap (no composite score), distribution + `Δ30d`, trend version markers, drill-down proxies + GitHub `#L<start>-L<end>` permalinks at `evaluatedSha`, judge-health footer; WCAG AA light-mode CSS gate. |

---

## 9. Incremental Delivery Plan (Commits ≤ 200 LOC)

After approval, implement on branch `issue-59-code-review`:
1. `docs/design/issue-59.md` (marked approved) + `quality/contract/layers.json` + minimal public facade exports in `quality/__init__.py` & `status_page/__init__.py` + `tools/run_tests.py` `REQUIRED_SUITES`.
2. `code_review/models.py`, `code_review/pricing.py`, `code_review/rubrics/rubric_v1.json`, `code_review/rubrics.py` + unit tests.
3. `code_review/context_extractor.py` (AST callers, test matcher, public API surface, proxies) + unit tests.
4. `code_review/prompts.py` + `code_review/validator.py` (evidence-before-score schemas + quote grounding validator) + unit tests.
5. `code_review/boundaries/{__init__,judge}.py` (`JudgeRunner` ABC, `AgyJudgeRunner`, `FallbackJudgeRunner`) + `code_review/tests/fakes.py` + boundary tests.
6. `code_review/cache.py` + `code_review/pipeline.py` + `code_review/{__init__,cli,__main__}.py` + pipeline/CLI/mypy tests.
7. `status_page/registry.py` (`code_review` `ExternalSnapshotCollector`, 48h freshness) + tests.
8. `site/src/data/{types,codeReviewValidator,validators}.ts` + validator & contract tests.
9. `site/src/components/{QualityTrendChart,CodeReviewViews}.tsx` + `site/src/pages/{CodeReviewPage,registry}.tsx` + `styles.css` + SSR tests.
10. `code_review/README.md` + `docs/code-review.md` (nightly `.github/workflows/code-review.yml` snippet) + `status_page/README.md` update.

---

## 10. Approved Design Decisions (Confirmed by Owner)

1. **Default judge model chain**: `["claude-opus-5-5-medium", "claude-sonnet-5-5-medium", "gemini-4-neon-medium"]` (Opus first for review quality, Sonnet second, Gemini 4 Neon Medium final fallback — no separate opt-in flag).
2. **Package placement & CLI entrypoint**: Top-level `code_review/` package (`python3 -m code_review run ...`) at Band 2 in `quality/contract/layers.json` (`allowedDependencies: ["forecast_common", "quality", "status_page"]`), keeping `quality/` pure Band-0 and avoiding a `quality <-> status_page` cycle.
3. **Claude quota protection & nightly schedule**: Live quota guard via `agy usage --json` keeping Claude weekly & 5-hour usage below `--max-claude-quota-pct 75.0` (with `--monthly-budget-usd 25.0` estimated API-equivalent USD tracking & fallback cap), and `code-review.yml` documented at `0 9 * * *` UTC (2 hours before `status-page.yml` at `0 11 * * *` UTC).
