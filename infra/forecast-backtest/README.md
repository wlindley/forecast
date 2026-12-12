# `infra/forecast-backtest`

Host-level cgroup v2 CPU, RAM, and I/O isolation on `agents-vm` (`e2-medium`: 2 vCPU, 3.8 GiB RAM) for running backtests and model training alongside `forecast-data` and `forecast-agent` without starving or OOM-killing other services.

## Consumer / Owner Guide

### 1. Provision host isolation on `agents-vm` (idempotent)
SSH via IAP as your OS Login user (`sudo`-capable), pull `main`, and run `setup.sh` against your private GCS bucket (artifacts land under `gs://<bucket>/backtest-artifacts`):
```bash
gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap
git -C /tmp/forecast pull origin main
PROJECT_ID=$(gcloud config get-value project)
sudo bash /tmp/forecast/infra/forecast-backtest/setup.sh "gs://${PROJECT_ID}-forecast-data"
```
Creates non-sudo `forecast-backtest` (`700` home) and `forecast-data-ro`, grants read-only POSIX ACLs on `/var/lib/forecast-data/{parquet,state.sqlite}` (leaving `/etc/forecast-data/env` at `600 forecast-data:forecast-data`), creates `/var/lib/forecast-backtest/{runs,artifacts}` (`750`) and `/etc/forecast-backtest/config.env`, downloads/verifies the GitHub Actions runner binary, and installs `forecast-backtest.slice` + `forecast-backtest-runner.service`.

### 2. Register the dedicated `forecast-backtest` runner once
Get `<TOKEN>` from GitHub Repo Settings → Actions → Runners → New self-hosted runner → Linux:
```bash
sudo -iu forecast-backtest
cd ~/actions-runner && ./config.sh \
  --url https://github.com/wlindley/forecast --token <TOKEN> \
  --name forecast-backtest --labels forecast-backtest --unattended
exit
sudo systemctl start forecast-backtest-runner.service
```
Do **not** run `./svc.sh install`: `forecast-backtest-runner.service` already wraps the runner inside `forecast-backtest.slice` with cgroup v2 caps and systemd hardening.

### 3. Verify cgroup v2 limits and least privilege
```bash
systemctl status forecast-backtest.slice forecast-backtest-runner.service
systemctl show forecast-backtest.slice \
  -p CPUAccounting -p CPUWeight -p CPUQuotaPerSecUSec \
  -p MemoryAccounting -p MemoryHigh -p MemoryMax -p MemorySwapMax \
  -p IOAccounting -p IOWeight
systemd-cgls /forecast-backtest.slice

sudo -u forecast-backtest ls /var/lib/forecast-data/parquet
sudo -u forecast-backtest touch /var/lib/forecast-data/.should-fail   # must fail
sudo -u forecast-backtest cat /etc/forecast-data/env                 # must fail
sudo -u forecast-backtest ls /home/forecast-agent                    # must fail
sudo -u forecast-backtest sudo -n true                               # must fail
```

### 4. Copy `.github/workflows/backtest.yml` once after merge
Because `forecast-agent` intentionally has no `Workflows` permission, copy this
workflow to `.github/workflows/backtest.yml` on `main` to enable on-demand runs
and weekly Sunday 11:00 UTC (03:00 PST / 04:00 PDT) scheduled runs that refresh
`gs://<bucket>/backtest-artifacts/candidates.json` ahead of the Sunday 17:00
Pacific `forecast-data-promote.timer`:

```yaml
# On-demand and weekly scheduled backtesting on the cgroup-isolated forecast-backtest runner.
# Security invariants: workflow_dispatch (owner-only) + schedule on main only (never pull_request*), single-flight concurrency.
name: backtest

on:
  schedule:
    # Sunday 11:00 UTC (03:00 PST / 04:00 PDT), ahead of the Sunday 17:00 Pacific promotion timer.
    - cron: "0 11 * * 0"
  workflow_dispatch:
    inputs:
      spec_path:
        description: "Optional backtest spec file path (e.g. backtesting/presets/canonical_smoke.yaml)"
        required: false
        default: ""
        type: string
      mode:
        description: "Execution mode (verify, train_and_verify, or monte_carlo)"
        required: false
        default: "verify"
        type: choice
        options: [verify, train_and_verify, monte_carlo]
      models:
        description: "Comma-separated model names (or 'all', or artifact:<id>)"
        required: false
        default: "all"
        type: string
      series:
        description: "Comma-separated series refs (source/level[/key] or source:level[:key])"
        required: false
        default: "heatpump/fleet_total,nz_emi/total/NZ"
        type: string
      start_date:
        description: "UTC ISO start date (YYYY-MM-DD)"
        required: false
        default: ""
        type: string
      end_date:
        description: "UTC ISO end date (YYYY-MM-DD)"
        required: false
        default: ""
        type: string
      horizon_seconds:
        description: "Forecast horizon in seconds"
        required: false
        default: "3600"
        type: string
      mc_trials:
        description: "Monte Carlo trials (0 for non-MC modes)"
        required: false
        default: "0"
        type: string
      resume_run_id:
        description: "Optional prior run ID to resume"
        required: false
        default: ""
        type: string

permissions:
  contents: read

concurrency:
  group: forecast-backtest
  cancel-in-progress: false

jobs:
  backtest:
    if: (github.event_name == 'workflow_dispatch' && github.actor == 'wlindley') || (github.event_name == 'schedule' && github.ref == 'refs/heads/main')
    runs-on: [self-hosted, forecast-backtest]
    timeout-minutes: 360
    permissions:
      contents: write
    steps:
      - uses: actions/checkout@v4
        with:
          ref: main
      - name: Prepare isolated Python venv
        run: |
          venv="${FORECAST_BACKTEST_DIR}/venv"
          [[ -x ${venv}/bin/python ]] || python3 -m venv "${venv}"
          "${venv}/bin/pip" install --quiet --upgrade -r requirements.txt
      - name: Fetch previous models snapshot from status-data
        id: prev
        run: |
          prev_snap="${RUNNER_TEMP}/prev-models-latest.json"
          rm -f "${prev_snap}"
          if git ls-remote --exit-code --heads origin status-data >/dev/null 2>&1; then
            git fetch --depth 1 origin refs/heads/status-data
            git show FETCH_HEAD:snapshots/models/latest.json > "${prev_snap}" 2>/dev/null || rm -f "${prev_snap}"
          fi
          echo "prev_snap=${prev_snap}" >> "${GITHUB_OUTPUT}"
      - name: Run backtest and stage model snapshot
        id: run
        env:
          BT_SPEC_PATH: ${{ inputs.spec_path }}
          BT_MODE: ${{ inputs.mode }}
          BT_MODELS: ${{ inputs.models }}
          BT_SERIES: ${{ inputs.series }}
          BT_START_DATE: ${{ inputs.start_date }}
          BT_END_DATE: ${{ inputs.end_date }}
          BT_HORIZON_SECONDS: ${{ inputs.horizon_seconds }}
          BT_MC_TRIALS: ${{ inputs.mc_trials }}
          BT_RESUME_RUN_ID: ${{ inputs.resume_run_id }}
          PREV_SNAP: ${{ steps.prev.outputs.prev_snap }}
        run: |
          set -euo pipefail
          run_id="${BT_RESUME_RUN_ID:-gha-${GITHUB_RUN_ID}}"
          out_dir="${FORECAST_BACKTEST_DIR}/runs/${run_id}"
          raw_snap="${RUNNER_TEMP}/models-snapshot.json"
          snap_dir="${RUNNER_TEMP}/status-data"
          rm -rf "${snap_dir}"
          mkdir -p "${out_dir}" "${snap_dir}"
          args=(
            -m backtesting run
            --data-dir "${FORECAST_DATA_DIR}"
            --out-dir "${out_dir}"
            --artifacts-dir "${FORECAST_BACKTEST_DIR}/artifacts"
            --lock-path "${FORECAST_BACKTEST_DIR}/run.lock"
            --snapshot-out "${raw_snap}"
          )
          [[ -n ${FORECAST_ARTIFACT_BUCKET:-} ]] && args+=(--artifact-bucket "${FORECAST_ARTIFACT_BUCKET}")
          [[ -s ${PREV_SNAP} ]] && args+=(--previous-snapshot "${PREV_SNAP}")
          if [[ -n ${BT_RESUME_RUN_ID} ]]; then
            args+=(--resume-run-id "${BT_RESUME_RUN_ID}")
          else
            args+=(--run-id "${run_id}")
          fi
          if [[ -n ${BT_SPEC_PATH} ]]; then
            args+=(--spec "${BT_SPEC_PATH}")
          else
            # Scheduled runs leave workflow_dispatch inputs empty; default to canonical full-model verify.
            mode="${BT_MODE:-verify}"
            models="${BT_MODELS:-all}"
            series="${BT_SERIES:-heatpump/fleet_total,nz_emi/total/NZ}"
            horizon_seconds="${BT_HORIZON_SECONDS:-3600}"
            mc_trials="${BT_MC_TRIALS:-0}"
            args+=(
              --mode "${mode}"
              --models "${models}"
              --series "${series}"
              --horizon-seconds "${horizon_seconds}"
              --mc-trials "${mc_trials}"
            )
            [[ -n ${BT_START_DATE} ]] && args+=(--start-date "${BT_START_DATE}")
            [[ -n ${BT_END_DATE} ]] && args+=(--end-date "${BT_END_DATE}")
          fi
          "${FORECAST_BACKTEST_DIR}/venv/bin/python" "${args[@]}"
          "${FORECAST_BACKTEST_DIR}/venv/bin/python" -m status_page import-external \
            --section models --file "${raw_snap}" --history-dir "${snap_dir}"
          echo "out_dir=${out_dir}" >> "${GITHUB_OUTPUT}"
          echo "snap_dir=${snap_dir}" >> "${GITHUB_OUTPUT}"
      - name: Upload full prediction artifacts
        uses: actions/upload-artifact@v4
        with:
          name: backtest-${{ github.run_id }}
          path: ${{ steps.run.outputs.out_dir }}
          retention-days: 30
      - name: Publish snapshots/models/latest.json to status-data
        env:
          SNAP_DIR: ${{ steps.run.outputs.snap_dir }}
        run: |
          if [[ -s "${SNAP_DIR}/snapshots/models/latest.json" ]]; then
            bash infra/status-page/push_history.sh \
              --repo-dir . --history-dir "${SNAP_DIR}" \
              --branch status-data --remote origin \
              --message "Update backtest models snapshot (${GITHUB_RUN_ID})"
          fi
```
After pushing to `status-data`, trigger `status-page.yml` manually (or wait for its scheduled build) to republish the GitHub Pages site with the updated `Model Performance` section.

## Maintainer Guide

- `systemd/forecast-backtest.slice`: cgroup v2 caps (`CPUWeight=10`, `CPUQuota=75%`, `MemoryHigh=1024M`, `MemoryMax=1536M`, `MemorySwapMax=256M`, `IOWeight=10`, CPU/Memory/IO accounting enabled) keeping >= 1.25 vCPU and RAM headroom free on `e2-medium`.
- `systemd/forecast-backtest-runner.service.template`: Runs `run.sh` in `forecast-backtest.slice` (`User=forecast-backtest`, `Group=forecast-backtest`, `SupplementaryGroups=forecast-data-ro`, `Nice=19`, `IOSchedulingClass=idle`, single-threaded BLAS/OpenMP caps, `NoNewPrivileges=true`, `PrivateTmp=true`, `ProtectSystem=strict`, `ReadWritePaths=/var/lib/forecast-backtest /home/forecast-backtest`, `ReadOnlyPaths=/var/lib/forecast-data`, `InaccessiblePaths=-/etc/forecast-data -/home/forecast-agent -/home/forecast-deploy`).
- `lib.sh`: Pure validation and rendering helpers tested without root by `tests/test_lib.py`.
- `setup.sh`: Idempotent root provisioner; validates args before root check and applies read-only POSIX ACLs (`rx`/`rX`/`r` + default ACL on `parquet/`) so `forecast-data` ownership, `.gcloud`, and `/etc/forecast-data/env` stay untouched.

### Running tests
```bash
python3 tools/run_tests.py infra/forecast-backtest/tests
```
