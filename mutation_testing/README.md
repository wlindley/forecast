# `mutation_testing/` — Advisory Nightly Rotating Mutation Testing

Band-2 stdlib-only package implementing Phase 3a of the Code Quality initiative (Issue #64): time-boxed, hotspot-ordered nightly mutation testing with content-hash caching and `status-data` snapshot persistence.

## User / Consumer Usage

Install the mutation tooling in your nightly environment (intentionally kept out of `requirements.txt`):

```bash
python3 -m pip install "cosmic-ray>=8.3,<9" "pytest>=8,<9"
```

Preview the prioritized rotation queue without running mutants:

```bash
python3 -m mutation_testing plan --repo-dir . --history-dir /tmp/status-data --json
```

Execute a time-boxed nightly run and persist `snapshots/mutation/{latest.json,history.jsonl}`:

```bash
python3 -m mutation_testing run \
  --repo-dir . \
  --history-dir /tmp/status-data \
  --time-budget-minutes 20 \
  --max-modules 0 \
  --stale-days 14
```

See [`docs/mutation-testing.md`](../docs/mutation-testing.md) for the exact `.github/workflows/mutation-testing.yml` setup on `ubuntu-latest`.

## Developer / Maintainer Architecture

- **Layer contract**: Band 2 (`allowedDependencies: ["forecast_common", "quality", "status_page"]`), importing upstream packages strictly via public facades.
- **Internal one-way DAG**:
  `__main__.py` -> `cli.py` -> `__init__.py` -> `pipeline.py` -> `{discovery.py, scheduler.py, snapshot_builder.py, boundaries/{runner,cosmic_ray}.py}` -> `models.py`.
- **Tool isolation**: External mutation execution lives behind `MutationRunner(ABC)` (`boundaries/runner.py`), with `CosmicRayMutationRunner` (`boundaries/cosmic_ray.py`) running each module inside an isolated temporary working copy so mid-module timeouts never leave mutated source files behind.
- **Rotation priority**: Tier 0 unmeasured (`-hotspot_rank`) -> Tier 1 changed code/tests/tool (`-hotspot_rank, -age_days`) -> Tier 2 stale/forced (`age_days * (hotspot_rank + 0.1)` so 0-churn files never starve). Unchanged modules younger than `--stale-days` are skipped via `(path, module_sha256, test_suite_sha256, tool_version)`.
- **Tests**: `python3 tools/run_tests.py mutation_testing/tests` (zero mocks; hand-written fakes in `mutation_testing/tests/fakes.py` subclassing ABC boundaries, plus `mypy` gate).
