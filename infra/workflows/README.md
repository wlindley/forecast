# `infra/workflows` — Thin GitHub Actions Workflow Scripts

Checked-in shell entrypoints invoked by `.github/workflows/*.yml`. Keeping workflow YAML files minimal and putting all shell logic here enables `bash -n`/`shellcheck -x` linting, real unit testing, shared helpers, and clean reviews without duplicating inline YAML scripts.

## User / Consumer Guide

Each `.github/workflows/<name>.yml` delegates its `run:` steps to the matching script below:

| Workflow YAML | Script Entrypoint | Purpose |
|---|---|---|
| `.github/workflows/tests.yml` | `infra/workflows/tests.sh` | Install Python deps and run `python3 tools/run_tests.py` |
| `.github/workflows/agy-smoke.yml` | `infra/workflows/agy-smoke.sh` | Verify `agy` CLI and every configured model on `forecast-agent` |
| `.github/workflows/deploy.yml` | `infra/workflows/deploy.sh` | Resolve checked-out SHA and run `forecast_deploy.cli deploy` |
| `.github/workflows/issue-agent.yml` | `infra/workflows/issue-agent.sh` | Configure bot git identity and run `issue_agent.dispatch` |
| `.github/workflows/code-review.yml` | `infra/workflows/code-review.sh` | Seed `status-data`, run `code_review run`, and push history |
| `.github/workflows/mutation-testing.yml` | `infra/workflows/mutation-testing.sh` | Install mutation tools, seed `status-data`, run `mutation_testing run`, and push history |
| `.github/workflows/agents-vm-snapshots.yml` | `infra/workflows/agents-vm-snapshots.sh` | Collect `active_model`, `pipeline_health`, and `ops_harness` snapshots and push history |
| `.github/workflows/status-page.yml` | `infra/workflows/status-page.sh` | Build SPA, hash `appVersion`, build/validate `status_page`, push history, write `.nojekyll` |
| `.github/workflows/backtest.yml` | `infra/workflows/backtest.sh` (`run` / `publish`) | Prepare venv, run incremental or full backtests, stage snapshot (`run`); push snapshot and comment on merged PR (`publish`) |

Shared helpers live in `infra/workflows/lib.sh`:
- `add_local_bin_to_path` — prepends `${HOME}/.local/bin` to `PATH` for `agy` on `agents-vm`.
- `fetch_status_data <dest_dir> [repo_dir] [remote] [branch]` — seeds a directory from the `status-data` orphan branch if present.
- `fetch_status_data_file <branch_path> <dest_file> [repo_dir] [remote] [branch]` — extracts a single file from `status-data` if present.
- `push_status_data <history_dir> <message> [repo_dir] [branch] [remote]` — pushes updated snapshots/history via `infra/status-page/push_history.sh`.

Run the workflow contract and shell script tests:
```bash
python3 tools/run_tests.py infra/workflows/tests
```

## Developer / Maintainer Guide

### Adding or Modifying a Workflow
1. Keep `.github/workflows/<name>.yml` declarative only: triggers, `permissions`, `concurrency`, `if`, `runs-on`, `timeout-minutes`, `uses:` actions, `env:` context/input forwarding, and `run: bash infra/workflows/<name>.sh` (with an optional single subcommand if a `uses:` action must run mid-job).
2. Place all shell logic in `infra/workflows/<name>.sh` (`chmod +x`, `#!/usr/bin/env bash`, `set -euo pipefail`, functions `< 30 LoC`, guarded `main` entrypoint).
3. Source `lib.sh` with `# shellcheck source=lib.sh` for shared helpers.
4. Run `python3 tools/run_tests.py infra/workflows/tests` to verify `bash -n`, `shellcheck -x`, and the `ThinWorkflowContractTest` drift gate.
