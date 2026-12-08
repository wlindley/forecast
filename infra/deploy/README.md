# `infra/deploy`

Automatic, zero-downtime deployment system for `forecast-data` on `agents-vm`
using a dedicated non-sudo `forecast-deploy` GitHub Actions self-hosted runner
and an immutable root-owned validator/activator (design:
[`docs/design/issue-40.md`](../../docs/design/issue-40.md)).

## Consumer / Owner Guide

### One-time setup after merging to `main`

1. **Commit the deploy workflow once** (from your laptop — the agent never edits
   `.github/workflows/`):
   ```bash
   git pull origin main
   cp infra/deploy/deploy.yml.template .github/workflows/deploy.yml
   git add .github/workflows/deploy.yml
   git commit -m "Add automatic deploy workflow"
   git push origin main
   ```

2. **Install `forecast-deploy` and migrate `/opt/forecast-data`** (on `agents-vm`
   via IAP SSH as your OS Login user with `sudo`):
   ```bash
   git -C /tmp/forecast pull origin main
   sudo bash /tmp/forecast/infra/deploy/setup.sh
   ```
   Idempotent: creates non-sudo `forecast-deploy` (`700` home), downloads and
   verifies the GitHub Actions runner into `~forecast-deploy/actions-runner/`
   if not yet installed, migrates any legacy `/opt/forecast-data/{app,venv}`
   directory into `/opt/forecast-data/releases/bootstrap` + `current` symlink,
   installs `/usr/local/lib/forecast-deploy` and
   `/usr/local/libexec/forecast-deploy-apply`, and validates
   `/etc/sudoers.d/forecast-deploy` with `visudo -cf`.

3. **Register the `forecast-deploy` runner once** (get `<TOKEN>` from GitHub
   Repo Settings → Actions → Runners → New self-hosted runner → Linux):
   ```bash
   sudo -iu forecast-deploy
   cd ~/actions-runner && ./config.sh \
     --url https://github.com/wlindley/forecast \
     --token <TOKEN> \
     --name forecast-deploy \
     --labels forecast-deploy \
     --unattended
   exit
   sudo bash -c 'cd /home/forecast-deploy/actions-runner && ./svc.sh install forecast-deploy && ./svc.sh start'
   ```
   *(Because `~forecast-deploy` is mode `700`, `cd` into it must run inside
   `sudo` as shown above. If you ever need to install the runner binary
   manually, run the **Download** commands from GitHub's "New self-hosted
   runner" page inside `~/actions-runner` before `./config.sh`.)*

4. **Verify:** Run the **deploy** workflow manually via GitHub Actions →
   **Run workflow** (`workflow_dispatch`, default `ref: main`) and confirm a
   green run and healthy `http://127.0.0.1:8080/api/health`.

### Manual rollback or release inspection on `agents-vm`

```bash
# List retained releases (newest first)
sudo -u forecast-deploy PYTHONPATH=/usr/local/lib/forecast-deploy \
  /usr/bin/python3 -m forecast_deploy.cli list-releases

# Roll back to the previous release (or pass --to <release_id>)
sudo -u forecast-deploy PYTHONPATH=/usr/local/lib/forecast-deploy \
  /usr/bin/python3 -m forecast_deploy.cli rollback
```
You can also re-deploy any prior commit SHA directly via GitHub Actions →
**deploy** → **Run workflow** with `ref: <commit-sha>`.

## Maintainer Guide

- **What auto-deploys on merge to `main`:** `forecast_data/**`,
  `requirements.txt`, and `infra/forecast-data/**` (`systemd/*.{service,timer}`
  and `/etc/forecast-data/config.env` layout paths).
- **What intentionally remains manual:** `infra/deploy/` (the root-owned trust
  anchor itself cannot self-modify), `infra/agents-vm/`, Cloud Run functions,
  and `/etc/forecast-data/env` (secrets). Re-run `sudo bash infra/deploy/setup.sh`
  after changes to `infra/deploy/`.
- **Module DAG** (`forecast_deploy/`, Python 3.12 stdlib only):
  - `cli.py` → `deployer.py`, `boundaries.py`, `models.py`
  - `apply_cli.py` → `apply_release.py`, `boundaries.py`, `models.py`
  - `deployer.py`, `apply_release.py` → `unit_validator.py`, `boundaries.py`, `models.py`
  - `unit_validator.py`, `boundaries.py` → `models.py`
- **Security invariants:**
  - `/usr/local/libexec/forecast-deploy-apply` runs with `#!/usr/bin/python3 -I`
    and rejects all CLI flags/path overrides.
  - `unit_validator.py` enforces an allowlist on every `forecast-data-*` unit
    in memory before any root write, and CI `unit-tests` runs the same validator
    against `infra/forecast-data/systemd/` on every PR.

### Running tests
```bash
python3 tools/run_tests.py infra/deploy/tests
```
