# `code_review` — Advisory Qualitative LLM Code Review (Phase 2)

Stdlib-only Python 3.12 package at **Band 2** of `quality/contract/layers.json`
that runs nightly anchored qualitative code reviews on `main` via headless `agy`
and publishes a `code_review` snapshot + compact history + persistent content-hash
cache to the `status-data` orphan branch (design:
[`docs/design/issue-59.md`](../docs/design/issue-59.md)).

## User / Consumer Guide

### CLI Usage
```bash
# Run one nightly review pass (evaluates up to 8 hotspot-ordered cache misses + 1 audit unit)
python3 -m code_review run \
  --repo-dir . \
  --history-dir /tmp/status-data

# Inspect active pinned BARS rubric version, SHA-256 hash, and prompt hash
python3 -m code_review rubric-info
```

Key flags on `run`:
- `--models`: comma-separated fallback chain (default:
  `claude-opus-5-5-medium,claude-sonnet-5-5-medium,gemini-4-neon-medium`).
- `--max-units`: maximum cache-miss modules scored per night (default: `8`).
- `--audit-units`: random unchanged cache-hit modules re-evaluated per night to
  measure rolling 30-day flip rate without mutating published scores (default: `1`).
- `--max-claude-quota-pct`: stop further LLM calls when `agy usage --json` reports
  Claude weekly or 5-hour usage `>=` this threshold (default: `75.0`).
- `--monthly-budget-usd`: fallback monthly estimated API-equivalent USD cap
  (default: `25.0`; pass `0` to disable).
- `--no-write-history`: dry-run without writing `cache.json` or snapshots.

### Core Invariants
- **Strictly advisory**: never gates PRs or merges and is never injected into
  `issue-agent` prompts.
- **No composite score**: publishes ordinal 1–5 BARS anchor levels per dimension
  (D1–D4), distributions with `Δ30d`, paired deterministic proxies, and verbatim
  grounded citations pinned to `module.evaluatedSha`.
- **Zero churn on unchanged code**: 5-tuple cache key
  `(unit_hash, callers_hash, rubric_version, prompt_hash, model_id)`.

### Running Tests
```bash
python3 tools/run_tests.py code_review/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG
- `proxies.py` *(leaf)* → `forecast_common.validation`: `D1Proxy`–`D4Proxy`, `ModuleProxies`.
- `telemetry.py` → `proxies.py`, `forecast_common`: `TokenUsage`, `QuotaUsage`, `SpendEntry`, `AuditRecord`.
- `pricing.py` → `telemetry.py`: conservative per-model API-equivalent USD estimation.
- `models.py` → `proxies.py`, `telemetry.py`, `forecast_common`: `Finding`, `DimensionScore`, `CacheKey`, `ModuleReview`, policy defaults.
- `rubrics.py` (+ `rubrics/rubric_v1.json`) → `models.py`, `status_page`: semver + SHA-256 pinned BARS rubric loader.
- `ast_helpers.py` *(leaf)* → stdlib `ast`: public API surface stripper & caller usage windows.
- `context_extractor.py` → `ast_helpers.py`, `models.py`, `quality`, `status_page`: `>50 SLOC` unit discovery, AST caller excerpts, test matcher, content hashes.
- `proxy_builder.py` → `context_extractor.py`, `proxies.py`, `quality`, `status_page`: post-scoring deterministic proxies (isolated from prompts).
- `prompts.py` → `context_extractor.py`, `models.py`, `rubrics.py`, `status_page`: Call A (D1/D2/D4), Call B (D3), retry prompts, strict evidence-before-score JSON schemas, `prompt_hash`.
- `validator.py` → `models.py`, `rubrics.py`: deterministic stdlib quote-grounding validator (zero fuzzy matching).
- `boundaries/{judge,quota,__init__}.py` → `models.py`, `telemetry.py`, `status_page`: `CommandRunner`, `JudgeRunner`, `AgyJudgeRunner`, `FallbackJudgeRunner`, `QuotaReader`, `AgyQuotaReader`.
- `cache.py` → `models.py`, `telemetry.py`, `forecast_common`, `status_page`: atomic `cache.json`, 30d flip-rate & monthly spend helpers.
- `snapshot_builder.py` → `models.py`, `rubrics.py`, `telemetry.py`, `forecast_common`, `status_page`: `JudgeHealthMetrics`, `SectionSnapshot`, `HistoryPoint`.
- `evaluator.py` → `boundaries`, `cache`, `context_extractor`, `models`, `pricing`, `prompts`, `rubrics`, `telemetry`, `validator`, `status_page`: single-unit 2-call evaluation, 1-retry grounding, cap checks, audit comparison.
- `pipeline.py` → orchestrator tying discovery, cache partition, hotspot-ordered misses, audits, and snapshot persistence together.
- `cli.py` / `__main__.py` → thin CLI entrypoint importing only public facades.

### Updating the BARS Rubric
1. Edit `code_review/rubrics/rubric_v1.json` and bump `rubricVersion` (semver).
2. Update `PINNED_RUBRIC_VERSION` and `PINNED_RUBRIC_SHA256` in `code_review/rubrics.py`.
3. `test_rubrics.py` enforces exact SHA-256 agreement so accidental rubric edits fail loudly.
4. Trend charts on `CodeReviewPage` automatically draw vertical version markers on `versionTag` transitions (`r<rubricVersion>@<modelId>`).
