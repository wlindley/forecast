# `infra/status-page/` — GitHub Pages Status Site Deployment Infrastructure

Deployment workflow template, orphan-branch history sync helper, and one-command
owner enablement script for `https://wlindley.github.io/forecast/`
(design: [`docs/design/issue-42.md`](../../docs/design/issue-42.md)).

---

## User / Owner Guide

### One-Time Enablement (After Merge)
From a clean local checkout of `main` with `gh` authenticated as the repo owner:

```bash
bash infra/status-page/enable-pages.sh
```

What this idempotent command does:
1. Configures GitHub Pages on `wlindley/forecast` to deploy from **GitHub Actions** (`build_type=workflow`).
2. Copies `infra/status-page/status-page.yml` to `.github/workflows/status-page.yml`.
3. Commits and pushes to `main`, triggering the initial `status-page` workflow run.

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

---

## Developer / Maintainer Guide

### Files & Responsibilities
- **`status-page.yml`**: Authoritative GitHub Actions workflow template installed into `.github/workflows/status-page.yml`. Runs on GitHub-hosted `ubuntu-latest` with `concurrency: { group: status-page-deploy, cancel-in-progress: false }` and least-privilege job permissions (`contents: write` on `build`; `pages: write` + `id-token: write` on `deploy`).
- **`push_history.sh`**: Persists `--history-dir` (`meta.json` + `snapshots/**`) onto the orphan `status-data` branch via an attached temporary `git worktree` (inheriting `actions/checkout@v4` auth headers without touching the `main` tree). Bootstraps the orphan branch on first run, skips empty commits when unchanged, and retries concurrent push races while merging append-only `history.jsonl` files by `pointId` and preserving sibling sections.
- **`enable-pages.sh`**: Idempotent owner CLI for configuring Pages (`POST` when 404, `PUT` when `legacy`, no-op when `workflow`) and installing `.github/workflows/status-page.yml`.

### Why Key Design Choices Exist
- **Content-hashed `appVersion` excluding `site/dist/data/*`**: Nightly refreshes and backend-only PRs keep `appVersion` identical so open browser tabs hot-swap updated JSON in place without reloading; frontend SPA changes flip `appVersion` and trigger an idle-deferred reload that restores route and scroll position.
- **Orphan `status-data` branch**: Avoids fighting `protect-main` branch protection, polluting `main`'s commit log, or bloating developer and parallel `issue-agent` checkouts.
- **No `pull_request*` triggers**: PRs are verified by the `unit-tests` job in `.github/workflows/tests.yml` (which auto-discovers `status_page/tests`, `site/tests`, and `infra/status-page/tests`). Keeping `status-page.yml` restricted to `main`, `schedule`, and `workflow_dispatch` ensures untrusted PR code never receives `contents: write` or `pages: write`.

### Running Tests
```bash
python3 tools/run_tests.py infra/status-page/tests
```
