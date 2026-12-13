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
set -a && source /etc/forecast-backtest/config.env && set +a
cd ~/actions-runner && ./config.sh \
  --url https://github.com/wlindley/forecast --token <TOKEN> \
  --name forecast-backtest --labels forecast-backtest --unattended
exit
sudo systemctl start forecast-backtest-runner.service
```
Sourcing `/etc/forecast-backtest/config.env` before `./config.sh` (or re-running `setup.sh` after registration) ensures `~/actions-runner/.path` lists classic-snap `gcloud` ahead of `/snap/bin` under `NoNewPrivileges=true`. Do **not** run `./svc.sh install`: `forecast-backtest-runner.service` already wraps the runner inside `forecast-backtest.slice` with cgroup v2 caps and systemd hardening.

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

### 4. GitHub Actions workflow (`.github/workflows/backtest.yml`)
The live workflow is checked in at [`.github/workflows/backtest.yml`](../../.github/workflows/backtest.yml) and delegates all shell logic to [`infra/workflows/backtest.sh`](../workflows/backtest.sh) (`run` and `publish` subcommands; see [`AGENTS.md`](../../AGENTS.md) and [`infra/workflows/README.md`](../workflows/README.md)). It enables:
- **Automatic incremental backtesting on merge to `main`** (when `forecasting/**` changes): evaluates only new, version-bumped, window-stale, or source-modified models on the pinned canonical window in `candidates.json`, merges updated rows/traces into `snapshots/models/latest.json`, writes `$GITHUB_STEP_SUMMARY`, and comments metrics on the merged PR (zero compute when only docs/tests/shared code changed).
- **Weekly Sunday 11:00 UTC full refresh** (`0 11 * * 0`, 03:00 PST / 04:00 PDT): rolls the trailing 30-day canonical window across all registered models (refreshing `gs://<bucket>/backtest-artifacts/candidates.json`) ahead of the Sunday 17:00 Pacific `forecast-data-promote.timer`.
- **Owner-only on-demand `workflow_dispatch`** for ad-hoc experiments, presets, or Monte Carlo runs.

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
