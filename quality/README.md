# `quality` — Deterministic Conformance Analyzers & Ratchet Gates

Stdlib-only Python 3.12 package enforcing architectural conformance and code-quality invariants across `wlindley/forecast` inside the existing `unit-tests` CI gate.

## CLI Usage

```bash
# Verify all conformance rules and ratchet allowlist (exit 0=pass, 1=fail, 2=error)
python3 -m quality check

# Print human-readable summary or JSON report (shared schema with Phase 1b status_page)
python3 -m quality report
python3 -m quality report --json
```

## Analyzers & Goodhart Pincers

1. **Module DAG & Boundary Integrity (`quality/analyzers/dag.py`)**
   - Import cycles (Tarjan SCC), package layer violations (`quality/contract/layers.json`), cross-package deep imports past `publicEntrypoints`, and thin-entrypoint checks (forbidding cross-package and same-package subpackage deep imports).
   - **Pincer:** per-package `__init__.py` `__all__` / re-export counts (`packageExports`).
2. **Function Size Tail & Module Depth (`quality/analyzers/fn_depth.py`)**
   - Tail count + top-10 offenders exceeding **30 SLOC** (excluding docstrings, comments, blank lines, and decorators).
   - **Pincers:** pass-through delegating function count and Ousterhout per-module depth ratio (`implementation LLOC / Σ(1 + params)`) + median depth ratio.
3. **Test-Double Hygiene (`quality/analyzers/tests_hygiene.py`)**
   - Bans `unittest.mock`, `MagicMock`, `Mock`, `AsyncMock`, and `patch`; requires fakes to live in `*/tests/fakes.py` and implement a `boundaries/` interface.
   - **Pincers:** zero-assertion test method count and `obj._private` attribute access count.
4. **Per-Module Documentation (`quality/analyzers/docs.py`)**
   - Verifies production module docstrings include both **User / Consumer** and **Maintainer / Developer** sections.

## Contract & Ratchet Rules

- `quality/contract/layers.json`: explicit one-way package DAG across `forecast_data`, `forecasting`, `status_page`, `quality`, `tools`, `infra`, and `site`.
- `quality/contract/allowlist.json`: strict baseline allowlist keyed by `<kind>:<path>:<symbol>`. Any new violation **or** any stale allowlist entry (once fixed in code) fails CI so debt can only shrink.
- Automated agents are prohibited from modifying `quality/contract/*` unless explicitly instructed by an issue.
