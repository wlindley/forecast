# `infra/forecast-data`

Idempotent VM setup and hardened `systemd` services/timers for running
`forecast_data` on `agents-vm` under a dedicated non-sudo `forecast-data` user
(design: [`docs/design/issue-12.md`](../../docs/design/issue-12.md)).

## Consumer / Owner Guide

### 1. Create the private GCS backup bucket (run from your laptop)
Replace `<PROJECT>` with your GCP project ID:
```bash
BUCKET="gs://<PROJECT>-forecast-data"
gcloud storage buckets create "${BUCKET}" \
  --project="<PROJECT>" \
  --location=us-west1 \
  --uniform-bucket-level-access \
  --public-access-prevention

# Grant agents-vm's service account access to ONLY this bucket.
gcloud storage buckets add-iam-policy-binding "${BUCKET}" \
  --member="serviceAccount:agents-vm@<PROJECT>.iam.gserviceaccount.com" \
  --role="roles/storage.objectAdmin"
```

### 2. Upload your NZ EMI Live API key (optional until approved)
```bash
stty -echo; printf "Paste NZ EMI Primary key: "; IFS= read -r EMI_KEY; stty echo; echo
printf 'NZ_EMI_API_KEY=%s\n' "$EMI_KEY" | \
  gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap --ssh-flag="-T" -- \
    'sudo install -d -m 750 /etc/forecast-data && sudo tee /etc/forecast-data/env >/dev/null && sudo chmod 600 /etc/forecast-data/env && if id -u forecast-data >/dev/null 2>&1; then sudo chown forecast-data:forecast-data /etc/forecast-data/env; fi'
unset EMI_KEY
```

### 3. Install or update on `agents-vm` (over IAP SSH)
```bash
git pull
sudo bash infra/forecast-data/setup.sh "gs://<PROJECT>-forecast-data"
```
`setup.sh` is idempotent: it preserves `/etc/forecast-data/env` (mode `600`,
owned by `forecast-data:forecast-data`), syncs the package into
`/opt/forecast-data/app`, refreshes `/opt/forecast-data/venv`, and enables the
timers below. Once PR 5 lands `forecast_data/web/app.py`, re-running `setup.sh`
automatically enables `forecast-data-web.service` on `127.0.0.1:8080`.

### 4. Run initial historical backfill, manual backup, or disaster recovery
Run manual CLI commands as the `forecast-data` user so file ownership stays
consistent:
```bash
# Resumable historical backfill (safe to interrupt and re-run)
sudo -u forecast-data env $(sudo cat /etc/forecast-data/config.env) \
  /opt/forecast-data/venv/bin/python -m forecast_data.cli backfill --source all --start 2020-09-10 --workers 2

# Trigger a manual backup or verify local integrity
sudo systemctl start forecast-data-backup.service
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

### 5. Inspect timers & logs
```bash
systemctl list-timers 'forecast-data-*'
journalctl -u 'forecast-data-*' -n 50 --no-pager
```

## Maintainer Guide

- `lib.sh`: pure, side-effect-free validation and config rendering helpers
  tested directly without root by `tests/test_lib.py`.
- `setup.sh`: idempotent host provisioner; validates arguments before checking
  root so boundary tests run without `sudo`.
- `systemd/*.{service,timer}`:
  - `forecast-data-poll-nz` (`*:0/5`, skipped via `ConditionFileNotEmpty` while `/etc/forecast-data/env` is empty)
  - `forecast-data-poll-heatpump` (`*:0/15`, 30m lookback, 2 workers)
  - `forecast-data-reconcile` (`02:30 UTC` daily)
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
