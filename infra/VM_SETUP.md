# VM Setup & Update Guide (`agents-vm`)

This guide covers provisioning a brand-new `agents-vm` from scratch and updating an existing VM idempotently.

## 1. Provision GCP Resources (one-time, from your laptop)

Target the dedicated GCP project (`agents-wlindley`, region `us-west1`, zone `us-west1-c`):

```bash
PROJECT_ID=agents-wlindley
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
REGION=us-west1
ZONE=us-west1-c
SA="agents-vm@${PROJECT_ID}.iam.gserviceaccount.com"
BUCKET="gs://${PROJECT_NUMBER}-forecast-data"

gcloud config set project "$PROJECT_ID"

gcloud iam service-accounts create agents-vm --display-name="Agents VM"
for role in roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA}" --role="$role"
done

gcloud compute networks create agents-vpc --subnet-mode=auto
gcloud compute routers create agents-router --network=agents-vpc --region="$REGION"
gcloud compute routers nats create agents-nat \
  --router=agents-router --region="$REGION" \
  --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
gcloud compute firewall-rules create allow-iap-ssh \
  --network=agents-vpc --direction=INGRESS --action=ALLOW \
  --rules=tcp:22 --source-ranges=35.235.240.0/20

gcloud compute instances create agents-vm \
  --zone="$ZONE" \
  --machine-type=e2-medium \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-balanced \
  --network=agents-vpc --no-address \
  --service-account="$SA" --scopes=cloud-platform \
  --shielded-secure-boot --shielded-vtpm --shielded-integrity-monitoring \
  --metadata=enable-oslogin=TRUE

gcloud storage buckets create "$BUCKET" \
  --project="$PROJECT_ID" --location="$REGION" \
  --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding "$BUCKET" \
  --member="serviceAccount:${SA}" --role="roles/storage.objectAdmin"
```

## 2. Bootstrap or Update Host State (idempotent, on `agents-vm`)

SSH into `agents-vm` as your default OS Login user (which has `sudo`):

```bash
gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap
```

Clone or update the repo and run the single idempotent setup script (safe to re-run anytime to apply updates to packages, users, units, or deploy helper):

```bash
REPO_DIR=/tmp/forecast
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull --ff-only origin main
else
  git clone https://github.com/wlindley/forecast.git "$REPO_DIR"
fi

BUCKET=$(sudo awk -F= '$1=="FORECAST_BACKUP_BUCKET"{print $2; exit}' /etc/forecast-data/config.env 2>/dev/null || true)
if [ -z "$BUCKET" ]; then
  PROJECT_NUMBER=$(curl -fsS -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/project/numeric-project-id)
  BUCKET="gs://${PROJECT_NUMBER}-forecast-data"
fi
sudo bash "$REPO_DIR/infra/setup-vm.sh" "$BUCKET"
```

One shared bucket (`gs://${PROJECT_NUMBER}-forecast-data`) holds both `forecast-data` backups (`snapshots/...`) and `forecast-backtest` / `forecasting` artifacts (`backtest-artifacts/...`); derive it dynamically rather than hardcoding the project number or bucket URI in the repo.

`infra/setup-vm.sh` runs in order:
1. `infra/agents-vm/bootstrap.sh` — base packages, unattended security upgrades, idempotent 2 GiB `/swapfile` (`vm.swappiness=10` in `/etc/sysctl.d/99-agents-vm-swap.conf`), Ops Agent.
2. `infra/agents-vm/add-agent.sh forecast-agent` — isolated non-sudo `forecast-agent` user, `agy` CLI, tmpfiles, lingering, and systemd `10-restart.conf` drop-in (`Restart=always`, `RestartSec=10`) on the installed `./svc.sh` runner unit.
3. `infra/forecast-data/setup.sh` — isolated `forecast-data` user, `/opt/forecast-data`, `/var/lib/forecast-data`, `/etc/forecast-data/env`, systemd timers/services.
   - `forecast-data-forecast.service` runs isolated per-horizon workers (`1h`, `1w`, `1m`) against SQLite schema v2 (`/var/lib/forecast-data/forecasting.sqlite`) and writes `active_model.json` plus companion `active_model_{1h,1w,1m}.json` snapshots. If restoring an older v1 SQLite backup, run `python -m forecasting.cli migrate-v2` as `forecast-data` with the forecast/promote timers stopped.
4. `infra/deploy/setup.sh` — isolated `forecast-deploy` user, root-owned `/usr/local/libexec/forecast-deploy-apply`, sudoers policy, runner binary.
5. `infra/forecast-backtest/setup.sh` — isolated `forecast-backtest` user, read-only `forecast-data-ro` ACLs, `forecast-backtest.slice` (`CPUQuota=150%`, `CPUWeight=10`, `IOWeight=10`, `MemoryHigh=1800M`, `MemoryMax=2200M`, `MemorySwapMax=512M`), runner service (`Nice=19`, `IOSchedulingClass=idle`, native BLAS/OpenMP thread pools capped at `2`), runner binary.
   - Neural/TSFM dependencies (including CPU-only PyTorch wheels via `--extra-index-url https://download.pytorch.org/whl/cpu`) are declared directly in `requirements.txt` and installed automatically into `${FORECAST_BACKTEST_DIR}/venv` (`/var/lib/forecast-backtest/venv`).

## 3. One-Time Secrets, Sign-In & Runner Registration

These interactive/secret steps cannot be automated in the repo script:

1. **Upload `forecast-agent` GitHub App key (`app.pem`)** (from your laptop):
   ```bash
   gcloud compute scp ./forecast-agent.private-key.pem agents-vm:/tmp/app.pem \
     --zone=us-west1-c --tunnel-through-iap
   gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap -- \
     'sudo install -d -o forecast-agent -g forecast-agent -m 700 ~forecast-agent/.config/forecast-agent && sudo install -o forecast-agent -g forecast-agent -m 600 /tmp/app.pem ~forecast-agent/.config/forecast-agent/app.pem && rm -f /tmp/app.pem'
   ```

2. **Upload optional NZ EMI Live API key** (from your laptop):
   ```bash
   stty -echo; printf "Paste NZ EMI Primary key: "; IFS= read -r EMI_KEY; stty echo; echo
   printf 'NZ_EMI_API_KEY=%s\n' "$EMI_KEY" | \
     gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap --ssh-flag="-T" -- \
       'sudo install -d -m 750 /etc/forecast-data && sudo tee /etc/forecast-data/env >/dev/null && sudo chmod 600 /etc/forecast-data/env && sudo chown forecast-data:forecast-data /etc/forecast-data/env'
   unset EMI_KEY
   ```

3. **Upload optional ERCOT ESR API credentials** (from your laptop — preserves existing `NZ_EMI_API_KEY` in `/etc/forecast-data/env`):
   ```bash
   printf "ERCOT API username (email): "; IFS= read -r ERCOT_USER
   stty -echo; printf "ERCOT API password: "; IFS= read -r ERCOT_PASS; stty echo; echo
   stty -echo; printf "ERCOT ESR API Primary key: "; IFS= read -r ERCOT_KEY; stty echo; echo
   printf 'ERCOT_API_USERNAME=%s\nERCOT_API_PASSWORD=%s\nERCOT_ESR_API_SUBSCRIPTION_KEY=%s\n' \
     "$ERCOT_USER" "$ERCOT_PASS" "$ERCOT_KEY" | \
     gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap --ssh-flag="-T" -- \
       'sudo install -d -m 750 /etc/forecast-data && tmp=$(mktemp) && (sudo cat /etc/forecast-data/env 2>/dev/null || true) | grep -vE "^(ERCOT_API_USERNAME|ERCOT_API_PASSWORD|ERCOT_ESR_API_SUBSCRIPTION_KEY)=" >"$tmp" || true; cat >>"$tmp"; sudo install -o forecast-data -g forecast-data -m 600 "$tmp" /etc/forecast-data/env && rm -f "$tmp"'
   unset ERCOT_USER ERCOT_PASS ERCOT_KEY
   ```

4. **Sign `agy` in as `forecast-agent`** (on `agents-vm`):
   ```bash
   sudo -u forecast-agent -i bash -c '~/.local/bin/agy auth login'
   ```

5. **Register the 3 self-hosted GitHub Actions runners** (fetch registration tokens from GitHub Repo Settings → Actions → Runners):
   - **`forecast-agent`** (label `forecast-agent`): configure in `~forecast-agent/actions-runner/` as `forecast-agent`, install its systemd service (`sudo bash -c 'cd ~forecast-agent/actions-runner && ./svc.sh install forecast-agent && ./svc.sh start'`), then re-run `sudo bash "$REPO_DIR/infra/setup-vm.sh" "$BUCKET"` so `add-agent.sh` attaches the `10-restart.conf` auto-restart drop-in.
   - **`forecast-deploy`** (label `forecast-deploy`): configure in `~forecast-deploy/actions-runner/` as `forecast-deploy`, then install its systemd service (`sudo bash -c 'cd ~forecast-deploy/actions-runner && ./svc.sh install forecast-deploy && ./svc.sh start'`).
   - **`forecast-backtest`** (label `forecast-backtest`): as `forecast-backtest`, run `set -a && source /etc/forecast-backtest/config.env && set +a` before `./config.sh` in `~forecast-backtest/actions-runner/` (or re-run `infra/setup-vm.sh` after registration) so `~/actions-runner/.path` includes classic-snap `gcloud` ahead of `/snap/bin` under `NoNewPrivileges=true`. Do **not** run `./svc.sh install`; instead start the cgroup-bounded unit installed by `setup-vm.sh`:
     ```bash
     sudo systemctl enable --now forecast-backtest-runner.service
     ```

6. **Restore data from GCS (or run initial backfill)** (on `agents-vm`):
   ```bash
   sudo systemctl stop forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
     forecast-data-poll-ercot.timer forecast-data-reconcile.timer forecast-data-backup.timer
   sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
     /opt/forecast-data/venv/bin/python -m forecast_data.cli restore --snapshot latest --catch-up
   sudo systemctl start forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
     forecast-data-poll-ercot.timer forecast-data-reconcile.timer forecast-data-backup.timer
   ```

   After uploading ERCOT credentials, run the one-time resumable historical backfill (from `2025-05-29` onward, ~20–30 minutes at ERCOT's 30 req/min rate limit):
   ```bash
   sudo -u forecast-data bash -c 'set -a && source /etc/forecast-data/config.env && source /etc/forecast-data/env && set +a && /opt/forecast-data/current/venv/bin/python -m forecast_data.cli backfill --source ercot --start 2025-05-29 --workers 1'
   ```
