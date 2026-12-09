# Nightly Rotating Mutation Testing Workflow Setup (`mutation-testing.yml`)

The rotating mutation testing pipeline (`mutation_testing/`) runs on GitHub-hosted
`ubuntu-latest` (never on self-hosted `agents-vm`), requires zero LLM calls or
custom secrets, and pushes advisory mutation snapshots (`snapshots/mutation/*`)
to the `status-data` orphan branch via `infra/status-page/push_history.sh`.

Consistent with repository policy (no duplicate workflow templates under `infra/`
and no automated edits to `.github/workflows/`), commit the exact workflow below
as `.github/workflows/mutation-testing.yml` after merging Issue #64.

## `.github/workflows/mutation-testing.yml`

```yaml
name: Nightly Rotating Mutation Testing

on:
  schedule:
    # 10:00 UTC daily — between code-review.yml (09:00 UTC) and status-page.yml
    # (11:00 UTC) so fresh mutation scores appear in the daily Pages rebuild.
    - cron: "0 10 * * *"
  workflow_dispatch:
    inputs:
      time_budget_minutes:
        description: "Wall-clock budget in minutes before stopping cleanly"
        required: false
        default: "20"
      max_modules:
        description: "Optional max modules to evaluate (0 = unlimited within budget)"
        required: false
        default: "0"

permissions:
  contents: write

concurrency:
  group: mutation-testing
  cancel-in-progress: false

jobs:
  mutation-testing:
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    timeout-minutes: 35
    steps:
      - name: Checkout main (full history for Tornhill hotspots)
        uses: actions/checkout@v4
        with:
          ref: main
          fetch-depth: 0

      - name: Set up Python 3.12
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip

      - name: Install repo dependencies and pinned mutation tooling
        run: |
          python3 -m pip install --upgrade pip
          python3 -m pip install -r requirements.txt
          python3 -m pip install "cosmic-ray>=8.3,<9" "pytest>=8,<9"

      - name: Fetch existing status-data history and mutation cache
        run: |
          rm -rf "${RUNNER_TEMP}/status-data"
          mkdir -p "${RUNNER_TEMP}/status-data"
          if git ls-remote --exit-code --heads origin status-data >/dev/null 2>&1; then
            git fetch --depth 1 origin refs/heads/status-data
            git archive FETCH_HEAD | tar -x -C "${RUNNER_TEMP}/status-data"
          fi

      - name: Run time-boxed rotating mutation testing
        env:
          TIME_BUDGET_MINUTES: ${{ inputs.time_budget_minutes || '20' }}
          MAX_MODULES: ${{ inputs.max_modules || '0' }}
        run: |
          python3 -m mutation_testing run \
            --repo-dir . \
            --history-dir "${RUNNER_TEMP}/status-data" \
            --time-budget-minutes "${TIME_BUDGET_MINUTES}" \
            --max-modules "${MAX_MODULES}" \
            --stale-days 14

      - name: Push mutation snapshot and history to status-data
        run: |
          bash infra/status-page/push_history.sh \
            --repo-dir . \
            --history-dir "${RUNNER_TEMP}/status-data" \
            --branch status-data \
            --message "Update rotating mutation testing snapshot"
```

## Post-Merge Verification

1. Commit `.github/workflows/mutation-testing.yml` on `main` (via a short PR or direct owner commit).
2. Run a fast smoke test on `main` capped to 2 modules:
   ```bash
   gh workflow run mutation-testing.yml --ref main -f time_budget_minutes=10 -f max_modules=2
   gh run watch --exit-status
   ```
3. Rebuild and deploy the GitHub Pages site so the new mutation scores appear immediately (otherwise `status-page.yml` picks them up automatically at 11:00 UTC daily):
   ```bash
   gh workflow run status-page.yml --ref main
   gh run watch --exit-status
   ```
4. Open `https://wlindley.github.io/forecast/#code_quality` and verify:
   - The **Mutation Score** column and relative age badges in **Top-15 Behavioral Hotspots**.
   - The **Mutation Testing** card with weighted score, rotating coverage progress bar, and collapsible surviving-mutant GitHub `#L<line>` permalinks.

## Notes & Safeguards

- **Isolated workspaces**: `CosmicRayMutationRunner` copies the repo (excluding `.git`, `node_modules`, `__pycache__`) into a fresh temporary directory per module, so hard timeouts never leave mutated files in the checkout.
- **Content-hash skipping**: unchanged modules whose owning test suite and tool version have not changed are skipped for `--stale-days` (`14` days) before rotating back in by `age_days * (hotspot_rank + 0.1)`.
- **Zero-noise persistence**: `push_history.sh` delegates to `status_page merge-history`, updating `snapshots/mutation/latest.json` and appending `snapshots/mutation/history.jsonl` without disturbing other sections.
- **Strictly advisory in Phase 3a**: never gates PRs, and `CodeQualityCollector` degrades cleanly to `pending` / `unavailable` if `snapshots/mutation/latest.json` is missing or corrupt.
