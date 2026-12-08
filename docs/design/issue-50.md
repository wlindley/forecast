# Issue #50: Code Quality (Phase 1a) — Deterministic Conformance Analyzers & Ratchet Gates

Status: **proposed (awaiting approval)**

## 1. Goals & Scope

Build a Python 3.12 **stdlib-only** `quality/` package providing deterministic architectural-conformance and code-quality analyzers with Goodhart pincers, an explicit layer/allowlist contract under `quality/contract/`, and a strict ratchet test suite (`quality/tests/test_conformance.py`) registered in `REQUIRED_SUITES` inside `tools/run_tests.py`.

Checks run inside the existing required `unit-tests` CI check with **zero** `.github/workflows/` or branch-ruleset edits, and emit typed frozen-dataclass JSON payloads ready for Phase 1b (`status_page` `CodeQualityCollector` + `site/` UI).

**Out of scope:** `status_page` collector, `site/` UI, `coverage.py`, git hotspots (Phase 1b); nightly LLM reviews via `agy` (Phase 2); mutation testing, temporal coupling, cognitive complexity (Phase 3); refactoring pre-existing allowlisted violations or editing `.github/workflows/`.

## 2. Architecture & Strict One-Way Module DAG

All `quality/` modules use stdlib only (`ast`, `tokenize`, `json`, `pathlib`, `dataclasses`, `enum`, `re`, `statistics`, `argparse`), frozen dataclasses, functions `< 30 SLOC`, and `User docs:` + `Maintainer docs:` headers on every production module — passing its own conformance gate with **zero** allowlist entries.

```mermaid
flowchart TD
  MAIN["__main__.py"] --> CLI["cli.py (thin CLI: check, report)"]
  CLI --> INIT["__init__.py (public facade + __all__)"]
  INIT --> RUN["runner.py (orchestrate analyzers + ratchet)"]
  INIT --> CON["contract.py (layers.json & allowlist.json)"]
  INIT --> SCH["schema.py (frozen models + JSON codecs)"]
  RUN --> CON
  RUN --> DAG["analyzers/dag.py (graph, Tarjan SCC, layers, deep imports, entrypoints, __all__)"]
  RUN --> FN["analyzers/fn_depth.py (>30 SLOC tail, pass-throughs, depth ratio)"]
  RUN --> TST["analyzers/tests_hygiene.py (mocks, fakes, boundaries, zero-assert & _private)"]
  RUN --> DOC["analyzers/docs.py (User/Consumer & Maintainer docstrings)"]
  RUN --> RAT["ratchet.py (allowlist matching, gating, stale-entry detection)"]
  RUN --> SCH
  DAG --> DIS["discovery.py (file discovery & module-name resolution)"]
  DAG --> CON
  DAG --> SCH
  FN --> DIS
  FN --> SCH
  TST --> DIS
  TST --> SCH
  DOC --> DIS
  DOC --> SCH
  RAT --> CON
  RAT --> SCH
  CON --> SCH
  DIS --> SCH
```

`quality/__init__.py` never imports `cli.py`, so `cli.py -> quality` is acyclic and satisfies even the strictest thin-entrypoint rule while keeping `__all__` small (~10 symbols).

## 3. Shared Schema (`quality/schema.py`) & Contract (`quality/contract/`)

Mirrors `status_page/models.py` (`SCHEMA_VERSION = 1`, frozen dataclasses, `__post_init__` validation rejecting negative counts / NaN / Inf / empty strings, sorted tuples, camelCase `to_dict()` / `from_dict()` for Phase 1b & TypeScript mirroring in `site/src/data/types.ts`):

- **`ViolationKind(StrEnum)`**: `import_cycle`, `layer_violation`, `deep_import`, `thin_entrypoint`, `function_too_long`, `mock_import`, `stray_fake`, `fake_missing_boundary`, `missing_doc_section`.
- **`Violation(kind, path, symbol, line, detail)`**: `@property key -> f"{kind}:{path}:{symbol}"` (`line` is reported in diagnostics but excluded from `key` so unrelated line shifts don't churn `allowlist.json`).
- **`DagReport`**: `module_count`, `edge_count`, `cycles`, `package_exports: tuple[PackageExportMetric, ...]` (`package`, `public_export_count`, `has_explicit_all`), `violations`, plus derived per-kind counts.
- **`FunctionDepthReport`**: `max_sloc_limit` (30), `total_functions`, `over_limit_count` (tail only — no averages), `top_offenders: tuple[FunctionOffender, ...]` (`<=10`, sorted by `(-sloc, path, line, symbol)`), `pass_through_count`, `median_depth_ratio`, `module_depths: tuple[ModuleDepthMetric, ...]`, `violations`.
- **`TestHygieneReport`**: `test_file_count`, `test_method_count`, `mock_usage_count`, `stray_fake_count`, `fake_missing_boundary_count`, `zero_assertion_test_count`, `private_attr_access_count`, `violations`.
- **`DocsReport`**: `module_count`, `documented_count`, `missing_user_count`, `missing_maintainer_count`, `violations`.
- **`RatchetResult`**: `new_violations`, `allowlisted_violations`, `stale_allowlist_entries`, `@property passed -> bool` (true iff both `new_violations` and `stale_allowlist_entries` are empty).
- **`QualityReport`**: top-level envelope (`schema_version`, `dag`, `fn_depth`, `tests`, `docs`, `ratchet`, derived `all_violations`, `passed`, `summary_metrics()`).

### Contract Files & Agent Guardrail
1. **`quality/contract/layers.json`**: Declares the 6 packages (`forecast_data`, `forecasting`, `status_page`, `quality`, `tools`, `infra`) with `root`, `importRoots` (e.g. `issue_agent` under `tools`, `forecast_deploy` under `infra`), `allowedDependencies` (`forecasting -> forecast_data`, `status_page -> quality`, all others `[]`), `publicEntrypoints`, and `entrypoints` (`cli.py`, `apply_cli.py`, `web/app.py`, `main.py`, `__main__.py`, `run_tests.py`, `dispatch.py`, `smoke.py`). Validated acyclic at load time.
2. **`quality/contract/allowlist.json`**: Sorted list of `{ "key": "<kind>:<path>:<symbol>", "reason": "..." }` for pre-existing `main` violations only; validated for unique keys, valid `ViolationKind`, and non-empty reasons.
3. **`tools/issue_agent/worker_prompt.md`**: Add explicit prohibition under step 5 forbidding agents from editing `quality/contract/*` unless explicitly instructed by the issue (guarded by `tools/issue_agent/tests/test_prompt.py`).

## 4. Deterministic Analyzers & Current `main` Baseline

| Analyzer | Rules & Goodhart Pincers | Current `main` Baseline |
|---|---|---|
| **`dag`** (`analyzers/dag.py`) | Static AST import graph (absolute + relative); Tarjan SCC cycles (`import_cycle`); cross-package `allowedDependencies` (`layer_violation`); cross-package `publicEntrypoints` (`deep_import`); thin-entrypoint check (`thin_entrypoint`); **Pincer**: per-package `__init__.py` `__all__` / export counts (`package_exports`). | **0** cycles, **0** layer violations, **7** cross-pkg imports in `forecasting/` (6 `forecast_data.models` + 1 `forecast_data.storage.duckdb_store`). |
| **`fn_depth`** (`analyzers/fn_depth.py`) | `ast` + `tokenize` SLOC (excluding docstrings, comments, blank lines, decorators); flag `> 30 SLOC` (`function_too_long`), top-10 offenders, tail count only; **Pincer 1**: single-statement delegating `return f(<same args>)` pass-through count (excluding `@property`); **Pincer 2**: per-module `implementation LLOC / Σ(1 + params)` over public symbols (respecting `__all__` & `_`), plus median depth ratio (excluding empty re-export `__init__.py`). | **3** functions `>30 SLOC` (`duckdb_store.py:950` 36, `duckdb_store.py:615` 34, `analytics.py:710` 33); **2** pass-throughs; median depth **6.32** across 63 modules. |
| **`tests_hygiene`** (`analyzers/tests_hygiene.py`) | Scan `*/tests/*.py` via `ast`: ban `unittest.mock`, `MagicMock`, `Mock`, `AsyncMock`, `patch` (`mock_import`); ban fake/stub/dummy/spy/in-memory classes outside `*/tests/fakes.py` excluding `TestCase`/`@dataclass` (`stray_fake`); require non-`@dataclass` classes in `fakes.py` to inherit from a `*.boundaries*` import (`fake_missing_boundary`); **Pincers** (tracked, not gated): zero-assertion `test_*` methods & `obj._private` accesses (excluding `self`/`cls`/`__dunder__`). | **0** mock usages; **17** stray fakes outside `fakes.py`; **5** fakes missing `boundaries/` base; **4** zero-assert tests; **7** `_private` accesses. |
| **`docs`** (`analyzers/docs.py`) | Verify production module docstrings contain both `User`/`Consumer` and `Maintainer`/`Developer` section headers (`missing_doc_section`). | **69/76** documented; **7** stub `__init__.py`/`__main__.py` files missing sections. |

## 5. Ratchet Gate, CI Integration & Boundary Tests (TDD, Zero Mocks)

- **`quality/tests/test_conformance.py`**: runs `run_quality_analysis(REPO_ROOT)`; fails CI on any non-allowlisted violation, any stale allowlist entry (forcing allowlists to only shrink), or any violation inside `quality/` itself.
- **`quality/tests/test_typecheck.py`**: runs `mypy` on `quality` using `status_page/tests/test_typecheck.py` flags (`--no-incremental --cache-dir /dev/null`).
- **`tools/run_tests.py`**: adds `"quality/tests"` to `REQUIRED_SUITES`.
- **Unit test suite** (synthetic fixture repos in `tempfile.TemporaryDirectory()`, ~100% branch coverage, zero mocks):
  - `test_schema.py`: JSON round-trips, validation rejections (negative counts, NaN/Inf, >10 offenders, bad enum), line-independent `Violation.key`.
  - `test_contract.py` & `test_discovery.py`: schema/cycle/duplicate-key rejection; nested package & module resolution (`issue_agent`, `forecast_deploy`, flat scripts); ignored dirs.
  - `test_dag.py`: 2/3-node & self-loop Tarjan SCCs; layer violations; deep imports; relative imports; thin entrypoints; `__all__` vs implicit export counts.
  - `test_fn_depth.py`: 30 vs 31 SLOC boundary; multiline docstrings/comments/blank lines/decorators; top-10 cap & tie-breaking; pass-throughs vs transforms/`@property`; depth ratio with `__all__`, `_`, `self`/`cls`, dataclasses, empty `__init__.py`.
  - `test_tests_hygiene.py`: all mock import/usage forms; stray fakes vs `TestCase`/`@dataclass`; `fakes.py` direct/aliased `boundaries` inheritance; zero-assertion & `obj._private` pincers.
  - `test_docs.py`, `test_ratchet.py`, `test_cli.py`: doc header variants; allowlist match / new violation / stale entry / combined failure; CLI `check` & `report --json` exit codes (`0`/`1`/`2`).

## 6. Incremental Delivery Plan (Commits ≤ 200 LOC)

Implement on `issue-50-conformance-analyzers` in focused TDD commits:
1. `docs/design/issue-50.md` (approved) + `quality/schema.py` + `test_schema.py`.
2. `quality/contract.py` + `quality/discovery.py` + `test_contract.py` + `test_discovery.py`.
3. `quality/analyzers/dag.py` + `test_dag.py`.
4. `quality/analyzers/fn_depth.py` + `test_fn_depth.py`.
5. `quality/analyzers/tests_hygiene.py` + `test_tests_hygiene.py`.
6. `quality/analyzers/docs.py` + `quality/ratchet.py` + `test_docs.py` + `test_ratchet.py`.
7. `quality/{runner,cli,__init__,__main__}.py` + `test_cli.py` + `test_typecheck.py` + `quality/README.md`.
8. `quality/contract/{layers,allowlist}.json` + `test_conformance.py` + `tools/run_tests.py` + `tools/issue_agent/worker_prompt.md` (& `test_prompt.py`).

## 7. Design Choices to Confirm

1. **`forecast_data` `publicEntrypoints` in `layers.json`**:
   - **Recommended: strict `["forecast_data"]` (`__init__.py` only)** — allowlists the 7 existing `forecasting/* -> forecast_data.{models,storage.duckdb_store}` imports so cross-package imports ratchet strictly toward package `__init__.py` facades.
   - Alternative: `["forecast_data", "forecast_data.models"]` — treats `forecast_data.models` as a blessed schema entrypoint and allowlists only `forecast_data.storage.duckdb_store`.
2. **Thin-entrypoint check scope (`cli.py`, `web/app.py`, `main.py`)**:
   - **Recommended: forbid cross-package deep imports AND same-package deep imports past subpackage `__init__.py` facades** (e.g., `forecast_data/cli.py` reaching into `forecast_data.boundaries.clock`, `forecast_data.sources.registry`, `forecast_data.storage.duckdb_store`), while allowing composition-root CLIs to wire direct top-level modules (`builder`, `registry`, `ingest`) without bloating `__init__.py`'s `__all__`.
   - Alternative: forbid *all* non-`publicEntrypoints` imports in entrypoints (allowlisting ~25 existing intra-package entrypoint imports on `main`).
3. **`site/scripts/node_toolchain.py` & `site/tests/`**:
   - **Recommended: scope `layers.json` to the 6 packages listed in the issue (`forecast_data`, `forecasting`, `status_page`, `quality`, `tools`, `infra`)**.
   - Alternative: include `site` as a 7th leaf package immediately.
