# `infra/forecast-data`

Idempotent VM setup and hardened `systemd` services/timers for running
`forecast_data` on `agents-vm` under a dedicated non-sudo `forecast-data` user
(design: [`docs/design/issue-12.md`](../../docs/design/issue-12.md)).

## Consumer / Owner Guide

### 1. Create the private GCS backup bucket (run from your laptop)
Ensure `gcloud` is targeting your GCP **project ID** (e.g. `agents-wlindley` —
the lowercase string ID, not the numeric project number or a display name with
spaces/caps):
```bash
PROJECT_ID=$(gcloud config get-value project)
BUCKET="gs://${PROJECT_ID}-forecast-data"
SA="agents-vm@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud storage buckets create "$BUCKET" \
  --project="$PROJECT_ID" \
  --location=us-west1 \
  --uniform-bucket-level-access \
  --public-access-prevention

# Grant agents-vm's service account access to ONLY this bucket.
gcloud storage buckets add-iam-policy-binding "$BUCKET" \
  --member="serviceAccount:${SA}" \
  --role="roles/storage.objectAdmin"
```

### 2. Upload your NZ EMI Live API key (optional until approved, run from your laptop)
```bash
ZONE=us-west1-c
stty -echo; printf "Paste NZ EMI Primary key: "; IFS= read -r EMI_KEY; stty echo; echo
printf 'NZ_EMI_API_KEY=%s\n' "$EMI_KEY" | \
  gcloud compute ssh agents-vm --zone="$ZONE" --tunnel-through-iap --ssh-flag="-T" -- \
    'sudo install -d -m 750 /etc/forecast-data && sudo tee /etc/forecast-data/env >/dev/null && sudo chmod 600 /etc/forecast-data/env && if id -u forecast-data >/dev/null 2>&1; then sudo chown forecast-data:forecast-data /etc/forecast-data/env; fi'
unset EMI_KEY
```

### 3. Install or update on `agents-vm` (over IAP SSH)
SSH in as **your default OS Login user** (the account `gcloud compute ssh` lands
in, which has `sudo` — do **not** run as `forecast-agent` or `forecast-data`,
which are intentionally non-sudo accounts):
```bash
ZONE=us-west1-c
gcloud compute ssh agents-vm --zone="$ZONE" --tunnel-through-iap
```
Then on `agents-vm` (still as your default OS Login user):
```bash
REPO_DIR=/tmp/forecast
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull origin main
else
  git clone https://github.com/wlindley/forecast.git "$REPO_DIR"
fi
PROJECT_ID=$(gcloud config get-value project)
BUCKET="gs://${PROJECT_ID}-forecast-data"
sudo bash "$REPO_DIR/infra/forecast-data/setup.sh" "$BUCKET"
```
`setup.sh` is idempotent: it creates the non-sudo `forecast-data` user,
preserves `/etc/forecast-data/env` (mode `600`, owned by
`forecast-data:forecast-data`), stages `/opt/forecast-data/releases/bootstrap`
and its content-addressed venv under `/opt/forecast-data/venvs/`, points
`/opt/forecast-data/current` (plus `app` and `venv` compatibility symlinks) at
the active release, and enables the six timers plus `forecast-data-web.service`
on `127.0.0.1:8080`. Subsequent updates on merge to `main` are deployed
automatically by [`infra/deploy/`](../deploy/README.md).

### 4. Run initial historical backfill, manual backup, or disaster recovery
From your OS Login shell on `agents-vm`, run manual CLI commands via
`sudo -u forecast-data` with `/etc/forecast-data/config.env` loaded so
`PYTHONPATH`, `FORECAST_DATA_DIR`, `FORECAST_BACKUP_BUCKET`, and file ownership
stay consistent:
```bash
# Resumable historical backfill (safe to interrupt and re-run)
sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
  /opt/forecast-data/venv/bin/python -m forecast_data.cli backfill --source all --start 2020-09-10 --workers 2

# Trigger a manual backup, inspect weekly promotion dry-run, or verify local integrity
sudo systemctl start forecast-data-backup.service
sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
  /opt/forecast-data/venv/bin/python -m forecasting.cli promote --dry-run
sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
  /opt/forecast-data/venv/bin/python -m forecast_data.cli verify

# Disaster recovery from latest GCS snapshot + catch-up to now
sudo systemctl stop forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
  forecast-data-reconcile.timer forecast-data-backup.timer
sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
  /opt/forecast-data/venv/bin/python -m forecast_data.cli restore --snapshot latest --catch-up
sudo systemctl start forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
  forecast-data-reconcile.timer forecast-data-backup.timer
```

### 5. Open the web explorer privately (run from your laptop)
```bash
ZONE=us-west1-c
gcloud compute ssh agents-vm --zone="$ZONE" --tunnel-through-iap -- -L 8080:127.0.0.1:8080
```
Then open `http://localhost:8080` in your browser.

### 6. Inspect timers & logs (on `agents-vm`)
```bash
systemctl list-timers 'forecast-data-*'
sudo journalctl -u 'forecast-data-*' -n 50 --no-pager
```

## Maintainer Guide

- `lib.sh`: pure, side-effect-free validation and config rendering helpers
  tested directly without root by `tests/test_lib.py`.
- `setup.sh`: idempotent host provisioner; validates arguments before checking
  root so boundary tests run without `sudo`.
- `systemd/*.{service,timer}`:
  - `forecast-data-poll-nz` (`*:0/5`, skipped via `ConditionFileNotEmpty` while `/etc/forecast-data/env` is empty)
  - `forecast-data-poll-heatpump` (`*:0/15`, 30m lookback, 2 workers)
  - `forecast-data-forecast` (`*:0/5`, runs active forecaster and refreshes `active_model/latest.json`, `MemoryMax=512M`)
  - `forecast-data-promote` (`Sun 17:00 America/Los_Angeles`, `Persistent=false` so missed weekend runs never fire on weekdays; promotes the best verified candidate from `<FORECAST_BACKUP_BUCKET>/backtest-artifacts/candidates.json` with `MemoryMax=512M`)
  - `forecast-data-reconcile` (`02:30 UTC` daily, 14-day NZ lookback with checkpointed short-circuiting so multi-day gaps self-heal automatically)
  - `forecast-data-backup` (`03:30 UTC` daily, 1h after reconcile)
  - `forecast-data-web` (`127.0.0.1:8080`, enabled once `web/app.py` exists)
- Isolation: `forecast-data` is a non-sudo system user; `/etc/forecast-data/env`
  is `600 forecast-data:forecast-data` (unreadable by `forecast-agent`); every
  service runs with `ProtectSystem=strict`, `ProtectHome=true`,
  `NoNewPrivileges=true`, and `ReadWritePaths=/var/lib/forecast-data`.

### Running tests
```bash
python3 -m unittest discover -v -s infra/forecast-data/tests
```
