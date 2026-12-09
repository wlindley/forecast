# Nightly Qualitative Code Review Workflow Setup (`code-review.yml`)

The qualitative LLM code-review pipeline (`code_review/`) runs **only on `main`**
on the self-hosted `agents-vm` runner (never on pull requests, preserving the
trust boundary keeping untrusted PR code off `agents-vm`).

Consistent with repository policy (no duplicate workflow templates under `infra/`
and no automated edits to `.github/workflows/`), commit the exact workflow below
as `.github/workflows/code-review.yml` after merging Issue #59.

## `.github/workflows/code-review.yml`

```yaml
name: Nightly Qualitative Code Review

on:
  schedule:
    # 09:00 UTC daily — 2 hours before status-page.yml (11:00 UTC) so the fresh
    # `code_review` snapshot is included in the daily GitHub Pages rebuild.
    - cron: "0 9 * * *"
  workflow_dispatch:
    inputs:
      max_units:
        description: "Max cache-miss modules to evaluate this run"
        required: false
        default: "8"
      max_claude_quota_pct:
        description: "Stop LLM calls when Claude quota used >= this %"
        required: false
        default: "75"

permissions:
  contents: write

concurrency:
  # Share concurrency group with issue-agent on agents-vm so nightly reviews
  # never contend with an active worker turn.
  group: issue-agent
  cancel-in-progress: false

jobs:
  code-review:
    if: github.ref == 'refs/heads/main'
    runs-on: [self-hosted, forecast-agent]
    timeout-minutes: 45
    steps:
      - name: Checkout main (full history for Tornhill hotspots)
        uses: actions/checkout@v4
        with:
          ref: main
          fetch-depth: 0

      - name: Expose agy CLI on PATH
        run: echo "$HOME/.local/bin" >> "$GITHUB_PATH"

      - name: Fetch existing status-data history and cache
        run: |
          rm -rf "${RUNNER_TEMP}/status-data"
          mkdir -p "${RUNNER_TEMP}/status-data"
          if git ls-remote --exit-code --heads origin status-data >/dev/null 2>&1; then
            git fetch --depth 1 origin refs/heads/status-data
            git archive FETCH_HEAD | tar -x -C "${RUNNER_TEMP}/status-data"
          fi

      - name: Run anchored qualitative code review
        env:
          MAX_UNITS: ${{ inputs.max_units || '8' }}
          MAX_CLAUDE_QUOTA_PCT: ${{ inputs.max_claude_quota_pct || '75' }}
        run: |
          python3 -m code_review run \
            --repo-dir . \
            --history-dir "${RUNNER_TEMP}/status-data" \
            --max-units "${MAX_UNITS}" \
            --max-claude-quota-pct "${MAX_CLAUDE_QUOTA_PCT}"

      - name: Push code_review snapshot, history, and cache to status-data
        run: |
          bash infra/status-page/push_history.sh \
            --repo-dir . \
            --history-dir "${RUNNER_TEMP}/status-data" \
            --branch status-data \
            --message "Update qualitative code_review snapshot"
```

## Post-Merge Verification
1. Commit `.github/workflows/code-review.yml` on `main` (via a short PR or direct owner commit).
2. Run a quick manual smoke test on `main` with a small batch:
   ```bash
   gh workflow run code-review.yml --ref main -f max_units=2 -f max_claude_quota_pct=75
   gh run watch --exit-status
   ```
3. Rebuild and deploy the GitHub Pages site so the new `code_review` snapshot appears immediately (otherwise `status-page.yml` picks it up automatically at 11:00 UTC daily):
   ```bash
   gh workflow run status-page.yml --ref main
   gh run watch --exit-status
   ```
4. Open `https://wlindley.github.io/forecast/#code_review` and verify the heatmap, distribution strips, module drill-down permalinks, and judge-health footer.

## Notes & Safeguards
- **Model chain**: defaults to `claude-opus-5-5-medium` → `claude-sonnet-5-5-medium` → `gemini-4-neon-medium`, recording the exact `model_id` on every module evaluation row.
- **Claude quota protection**: queries `agy usage --json` before every module evaluation and halts further LLM calls once Claude weekly or 5-hour usage reaches `--max-claude-quota-pct` (`75%`), preserving headroom for interactive usage.
- **Zero-noise persistence**: `push_history.sh` delegates to `status_page merge-history`, which preserves `snapshots/code_review/cache.json` and merges `history.jsonl` atomically without touching other sections.
- **Strictly advisory**: never gates merges and never feeds into `tools/issue_agent/` prompts.
