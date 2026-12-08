# `status_page` — Static Status-Page Data Pipeline

Stdlib-only Python 3.12 package that produces versioned, content-hashed JSON
artifacts (`manifest.json` + per-section snapshots) and manages append-only
historical metrics for the `wlindley/forecast` GitHub Pages status site
(design: [`docs/design/issue-42.md`](../docs/design/issue-42.md)).

## User / Consumer Guide

### Core Data Contracts (`status_page.models`)
- `SectionStatus`: `"ok" | "stale" | "pending" | "error"`
- `SectionCategory`: `"overview" | "forecasting" | "pipeline" | "quality" | "ops"`
- `SectionSnapshot`: immutable per-section JSON contract (`data/sections/<id>.json`).
  Derives `data_path`, canonical SHA-256 `content_hash`, and `to_manifest_entry()`
  from a single source of truth.
- `SiteManifest`: immutable top-level `data/manifest.json` polled by the static SPA
  to hot-swap changed sections or reload cleanly on app-bundle updates.
- `HistoryPoint`: immutable deduplicated time-series point keyed by `point_id`.

### Reading & Writing History (`status_page.history_store`)
```python
from pathlib import Path
from status_page.history_store import FileSystemHistoryStore

store = FileSystemHistoryStore(Path("/path/to/status-data-checkout"))
latest = store.load_latest("overview")
points = store.load_history("overview")
```

History layout on disk (matching the `status-data` orphan branch):
- `meta.json` — `{"schemaVersion": 1, "updatedAt": "<iso-utc>"}`
- `snapshots/<section_id>/latest.json` — latest pre-aggregated snapshot
- `snapshots/<section_id>/history.jsonl` — append-only, chronologically sorted,
  deduplicated JSONL points

### Running Tests
```bash
python3 tools/run_tests.py status_page/tests
```

## Developer / Maintainer Guide

### Strict One-Way Module DAG (PR 1 Core)
- `codecs.py` *(leaf)*: slug/SHA validation, UTC ISO-8601 codecs, recursive JSON
  freezing (`MappingProxyType` + `tuple`), canonical JSON, SHA-256 hashing.
- `models.py` → `codecs.py`: frozen domain dataclasses & JSON codecs.
- `boundaries/clock.py` *(leaf)*: `Clock` ABC and `SystemClock`.
- `boundaries/git.py` → `models.py`, `codecs.py`: `GitReader` ABC and
  `SubprocessGitReader` (inject `run_cmd` in tests).
- `history_store.py` → `models.py`, `codecs.py`: `HistoryStore` ABC and atomic
  `FileSystemHistoryStore` (temp file + `os.replace`).

### Design Invariants
- **Zero external dependencies**: stdlib only so builds work in minimal CI and VM environments.
- **Public-safe immutability**: all payloads are validated for strict JSON (no `NaN`/`Inf`,
  string keys only) and recursively frozen at construction time.
- **Boundary fakes only**: unit tests use hand-written fakes in `status_page/tests/fakes.py`
  (`FakeClock`, `FakeGitReader`, `FakeRunCmd`, `InMemoryHistoryStore`) — no mocking frameworks.
- **Static typing**: `status_page/tests/test_typecheck.py` enforces `mypy` over all
  production and test modules in CI.
