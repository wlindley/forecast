# Nightly Qualitative Code Review Workflow Setup (`code-review.yml`)

The qualitative LLM code-review pipeline (`code_review/`) runs **only on `main`**
on the self-hosted `agents-vm` runner (never on pull requests, preserving the
trust boundary keeping untrusted PR code off `agents-vm`).

The live workflow is checked in at [`.github/workflows/code-review.yml`](../.github/workflows/code-review.yml) and delegates all shell logic to [`infra/workflows/code-review.sh`](../infra/workflows/code-review.sh) (see [`AGENTS.md`](../AGENTS.md) and [`infra/workflows/README.md`](../infra/workflows/README.md)).

## Verification
1. Ensure `.github/workflows/code-review.yml` is live on `main`.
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
