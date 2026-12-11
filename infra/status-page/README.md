# `infra/status-page/` — GitHub Pages Status Site Deployment Infrastructure

Orphan-branch history sync helper and one-command owner enablement script for
`https://wlindley.github.io/forecast/` (live workflow:
[`.github/workflows/status-page.yml`](../../.github/workflows/status-page.yml);
design: [`docs/design/issue-42.md`](../../docs/design/issue-42.md)).

---

## User / Owner Guide

### One-Time Enablement
From a local checkout of `main` with `gh` authenticated as the repo owner:

```bash
bash infra/status-page/enable-pages.sh
```

What this idempotent command does:
1. Verifies `.github/workflows/status-page.yml` is present in the repository.
2. Configures GitHub Pages on `wlindley/forecast` to deploy from **GitHub Actions** (`build_type=workflow`).

Use `--dry-run` first to preview without mutating GitHub Pages or git:

```bash
bash infra/status-page/enable-pages.sh --dry-run
```

### Deploy Cadence & Manual Triggers
- **Every merge/push to `main`** automatically rebuilds the SPA and status JSON bundle, persists updated history to the orphan `status-data` branch, and deploys to GitHub Pages.
- **Nightly schedule (`0 11 * * *`)** runs at 11:00 UTC (3:00 AM PST / 4:00 AM PDT), after `forecast-data-reconcile` (02:30 UTC) and `forecast-data-backup` (03:30 UTC).
- **Manual run**: trigger `status-page` from the GitHub Actions tab (`workflow_dispatch`) or `gh workflow run status-page.yml`.

### Inspecting Stored History (`status-data` Orphan Branch)
```bash
git fetch origin status-data
git show origin/status-data:meta.json
git show origin/status-data:snapshots/overview/history.jsonl
```

### Publishing `active_model` Snapshots from `agents-vm`
`forecast-data-forecast.timer` writes `/var/lib/forecast-data/snapshots/active_model/latest.json`
every 5 minutes as the unprivileged `forecast-data` user (zero GitHub credentials),
and `forecast-data-web.service` serves it read-only on loopback at
`http://127.0.0.1:8080/api/snapshots/active_model`.

To publish daily snapshots to `status-data` before the 11:00 UTC Pages rebuild,
add `.github/workflows/active-model-snapshot.yml` (owner-managed workflow) on `main`:

```yaml
name: Publish Active Forecaster Snapshot
on:
  schedule:
    - cron: "30 10 * * *"
  workflow_dispatch:
permissions:
  contents: write
concurrency:
  group: status-data-publish
  cancel-in-progress: false
jobs:
  publish:
    if: github.ref == 'refs/heads/main'
    runs-on: [self-hosted, forecast-agent]
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
        with:
          ref: main
      - name: Import active_model snapshot from loopback web API
        run: |
          rm -rf "${RUNNER_TEMP}/status-data"
          mkdir -p "${RUNNER_TEMP}/status-data"
          python3 -m status_page import-external \
            --section active_model \
            --url http://127.0.0.1:8080/api/snapshots/active_model \
            --history-dir "${RUNNER_TEMP}/status-data"
      - name: Push active_model snapshot and history to status-data
        run: |
          bash infra/status-page/push_history.sh \
            --repo-dir . \
            --history-dir "${RUNNER_TEMP}/status-data" \
            --branch status-data \
            --message "Update active_model status snapshot"
```

---

## Developer / Maintainer Guide

### Files & Responsibilities
- **`.github/workflows/status-page.yml`**: Live GitHub Actions workflow (validated directly by `infra/status-page/tests/test_workflow.py`). Runs on GitHub-hosted `ubuntu-latest` with `concurrency: { group: status-page-deploy, cancel-in-progress: false }` and least-privilege job permissions (`contents: write` on `build`; `pages: write` + `id-token: write` on `deploy`).
- **`push_history.sh`**: Persists `--history-dir` (`meta.json` + `snapshots/**`) onto the orphan `status-data` branch via an attached temporary `git worktree` (inheriting `actions/checkout@v4` auth headers without touching the `main` tree). Bootstraps the orphan branch on first run, skips empty commits when unchanged, and retries concurrent push races via `python3 -m status_page merge-history` while preserving sibling sections.
- **`enable-pages.sh`**: Idempotent owner CLI verifying `.github/workflows/status-page.yml` exists and configuring Pages (`POST` when 404, `PUT` when `legacy`, no-op when `workflow`).

### Why Key Design Choices Exist
- **Content-hashed `appVersion` excluding `site/dist/data/*`**: Nightly refreshes and backend-only PRs keep `appVersion` identical so open browser tabs hot-swap updated JSON in place without reloading; frontend SPA changes flip `appVersion` and trigger an idle-deferred reload that restores route and scroll position.
- **Orphan `status-data` branch**: Avoids fighting `protect-main` branch protection, polluting `main`'s commit log, or bloating developer and parallel `issue-agent` checkouts.
- **No `pull_request*` triggers**: PRs are verified by the `unit-tests` job in `.github/workflows/tests.yml` (which auto-discovers `status_page/tests`, `site/tests`, and `infra/status-page/tests`). Keeping `status-page.yml` restricted to `main`, `schedule`, and `workflow_dispatch` ensures untrusted PR code never receives `contents: write` or `pages: write`.

### Running Tests
```bash
python3 tools/run_tests.py infra/status-page/tests
```
