# Issue #40: Automatic Deployments for `forecast-data` on `agents-vm`

Status: **approved — implementing**

## 1. Decisions & Scope

Confirmed on Issue #40:
1. **Delivery mechanism (Option A):** GitHub Actions (`on: push: [main]` + manual `workflow_dispatch`) targeting a dedicated non-sudo `forecast-deploy` self-hosted runner on `agents-vm` (zero GCP credentials in GitHub; outbound HTTPS only).
2. **Deployment scope (no more manual `infra/forecast-data/setup.sh`):** Auto-deploy covers **both**:
   - Application code (`forecast_data/`), `requirements.txt` (Python venv), and restarting `forecast-data-web.service`.
   - `infra/forecast-data/` changes (`systemd/*.service`, `systemd/*.timer`, and `/etc/forecast-data/config.env` layout paths).
   - **Intentionally kept manual (rare):** `infra/deploy/` (the root-owned validator/sudoers trust anchor itself — cannot self-modify by design), `infra/agents-vm/` (host packages/Ops Agent), Cloud Run functions (`infra/webhook-dispatch/`, `infra/budget-guard/`), and `/etc/forecast-data/env` (API key secrets).
3. **Safety & rollback:** Atomic release directories (`/opt/forecast-data/releases/<release_id>` + `current` symlink), content-addressed venvs, post-restart `http://127.0.0.1:8080/api/health` verification, and automatic rollback (code + venv + systemd units) on failure.

## 2. Security Model & Trust Boundaries

| Principal | Can do | Cannot do |
|---|---|---|
| `forecast-agent` | Runs AI issue-agent workflows (`~/actions-runner`) | No `sudo`; cannot read `/etc/forecast-data/env`, `/home/forecast-deploy`, or write `/opt/forecast-data/*`; cannot push to `main` (ruleset requires owner approval + `unit-tests`) |
| `forecast-data` | Runs `forecast-data-*` services/timers; owns `/var/lib/forecast-data` (`750`) and `/etc/forecast-data/env` (`600`) | No `sudo`; `ProtectSystem=strict`, `ProtectHome=true`, `NoNewPrivileges=true`; read-only access to `/opt/forecast-data/current` |
| `forecast-deploy` | Runs `deploy.yml` (`push: [main]` + owner `workflow_dispatch`); owns `/opt/forecast-data/{releases,venvs}`; runs ONLY two root-helper subcommands via `sudo` | Cannot read `/etc/forecast-data/env` or `/var/lib/forecast-data`; cannot modify `/usr/local/lib/forecast-deploy` or `/etc/sudoers.d/`; cannot run arbitrary commands as `root` |
| `forecast-deploy-apply` (`root:root`, immutable) | Installed once by owner via `sudo bash infra/deploy/setup.sh`; validates unit files in memory, atomically swaps `/opt/forecast-data/current`, syncs validated `forecast-data-*.{service,timer}` units & `config.env`, reloads/restarts them, and prints `forecast-data-web` status/journal tail | Never executes repo scripts (`setup.sh`, `lib.sh`, or Python from the checkout) as `root`; runs under `#!/usr/bin/python3 -I` (isolated mode ignores `PYTHONPATH`/`PYTHON*`); never touches `/etc/forecast-data/env` |

### Key Hardening Invariants
- **No repo code runs as `root`:** `/usr/local/libexec/forecast-deploy-apply` is a tiny `#!/usr/bin/python3 -I` entrypoint importing ONLY `/usr/local/lib/forecast-deploy/forecast_deploy` (owned `root:root`, `755/644`).
- **Narrow `sudoers` (`/etc/sudoers.d/forecast-deploy`, `0440`, validated via `visudo -cf`):**
  ```sudoers
  Defaults:forecast-deploy !requiretty
  Defaults:forecast-deploy env_reset
  forecast-deploy ALL=(root) NOPASSWD: /usr/local/libexec/forecast-deploy-apply activate *
  forecast-deploy ALL=(root) NOPASSWD: /usr/local/libexec/forecast-deploy-apply status
  ```
- **Strict systemd unit allowlist (`unit_validator.py`):** Reads unit files once into memory (no TOCTOU) and rejects any unit violating:
  - Filename matches `^forecast-data-[a-z0-9-]+\.(service|timer)$`; regular files only (no symlinks); `forecast-data-web.service` must be present.
  - `.service`: allowlisted sections (`[Unit]`, `[Service]`, optional `[Install]`); mandatory `User=forecast-data`, `Group=forecast-data`, `NoNewPrivileges=true`, `ProtectSystem=strict`, `ProtectHome=true`, `PrivateTmp=true`, `ReadWritePaths=/var/lib/forecast-data`, `UMask=0027`, `WorkingDirectory=/opt/forecast-data/current` (or `/opt/forecast-data/app` for legacy rollback); `EnvironmentFile` strictly limited to `/etc/forecast-data/config.env` and `-/etc/forecast-data/env`; optional `Environment=` limited strictly to `FORECAST_[A-Z0-9_]+=<safe_val>` (blocks `LD_PRELOAD`, `PATH`, `PYTHONPATH`, etc.); `ExecStart` parsed with `shlex.split` must start with `/opt/forecast-data/current/venv/bin/python -m forecast_...` (or `/opt/forecast-data/venv/bin/python -m forecast_...`) and `serve` must not bind `0.0.0.0`; all lifecycle hooks (`ExecStartPre`, `ExecStartPost`, `ExecStop*`, `ExecReload`, `DynamicUser`, `RootDirectory`, capability directives) forbidden.
  - `.timer`: allowlisted sections (`[Unit]`, `[Timer]`, `[Install]`); `Unit=` must reference a `forecast-data-*.service` present in the same release; `WantedBy=timers.target`.
- **CI pre-merge parity:** `infra/deploy/tests/test_setup.py` runs `unit_validator.py` against the real `infra/forecast-data/systemd/` directory so any PR violating unit policy fails `unit-tests` before merge.
- **Workflow triggers (`.github/workflows/deploy.yml`, committed once by owner from `infra/deploy/deploy.yml.template`):**
  - `on.push.branches: [main]` with `paths: ['forecast_data/**', 'requirements.txt', 'infra/forecast-data/**']` (doc/agent edits don't restart the web server).
  - `on.workflow_dispatch` with optional `ref` input (default `main`) for manual re-deploy or SHA rollback.
  - Job `if:` restricts to `(github.event_name == 'push' && github.ref == 'refs/heads/main') || (github.event_name == 'workflow_dispatch' && github.actor == 'wlindley')`. Never `pull_request*`.
  - `permissions: { contents: read }`, `concurrency: { group: deploy-production, cancel-in-progress: false }`.

## 3. Filesystem Layout & Atomic Deploy / Rollback Flow

```text
/opt/forecast-data/
  .deploy.lock                     # fcntl.flock exclusive lock (forecast-deploy:forecast-deploy)
  releases/
    20261208T031500Z-a1b2c3d4e5f6/ # immutable release dir (755/644, forecast-deploy owned)
      forecast_data/
      requirements.txt
      infra/forecast-data/systemd/ # unit snapshot so rollback restores units too
      venv -> ../../venvs/<hash16> # content-addressed venv symlink
      release.json                 # {release_id, sha, deployed_at_utc, req_hash, units}
  venvs/
    <req_sha256_16>/               # built in place, marked complete by `.ready` sentinel
  current -> releases/<active_id>  # atomically swapped via os.replace (root owned)
  app -> current                   # compatibility symlink for manual CLI commands
  venv -> current/venv             # compatibility symlink for manual CLI commands
```

### Deploy Sequence
1. **Lock:** Acquire non-blocking/timed `fcntl.flock` on `/opt/forecast-data/.deploy.lock`.
2. **Pre-flight validate:** Validate `infra/forecast-data/systemd/*` in the checkout using `unit_validator.py` (fail fast before writing anything).
3. **Stage release:** Copy `forecast_data/`, `requirements.txt`, and `infra/forecast-data/systemd/` into `/opt/forecast-data/releases/<YYYYMMDDTHHMMSSZ-sha12>` with `a+rX,go-w` permissions and write `release.json`.
4. **Content-addressed venv:** Hash `requirements.txt` (`sha256[:16]`). If `/opt/forecast-data/venvs/<hash>/.ready` exists, reuse it (0s install; deploys take ~3s). Otherwise recreate `/opt/forecast-data/venvs/<hash>`, run `python3 -m venv` + `pip install -r requirements.txt`, enforce `a+rX,go-w`, and write `.ready`. Link `<release>/venv -> ../../venvs/<hash>`.
5. **Pre-activation smoke test:** Run `<release>/venv/bin/python -c "import forecast_data.cli, forecast_data.web.app"` with `PYTHONPATH=<release>`. Catches syntax/import errors before touching the live service.
6. **Activate (privileged):** Record `previous_release_id` (current target of `/opt/forecast-data/current`, if any), then invoke `sudo /usr/local/libexec/forecast-deploy-apply activate <release_id>`:
   - Re-validates `<release_id>` format, path containment, and all systemd units in memory.
   - Atomically replaces `/opt/forecast-data/current` -> `releases/<release_id>` via temp symlink + `os.replace`, ensuring `app` and `venv` compatibility symlinks exist.
   - Syncs `/etc/systemd/system/forecast-data-*.{service,timer}` (writes changed units atomically `0644 root:root`, disables & removes obsolete `forecast-data-*` units), refreshes `/etc/forecast-data/config.env` (`PYTHONPATH`/`PATH` -> `/opt/forecast-data/current`, preserving `FORECAST_BACKUP_BUCKET` and `FORECAST_DATA_DIR`), runs `systemctl daemon-reload`, enables/starts timers (restarting any timer whose unit bytes changed), and enables/restarts `forecast-data-web.service`.
7. **Health check:** Poll `http://127.0.0.1:8080/api/health` every 1s (5s request timeout, 30s total deadline) requiring HTTP `200` and JSON `{"status": "ok", ...}`.
8. **Auto-rollback on failure:** If activation or health check fails and `previous_release_id` exists, immediately invoke `sudo /usr/local/libexec/forecast-deploy-apply activate <previous_release_id>` (atomically restoring code, venv, AND systemd units), verify `/api/health` recovers, capture `sudo forecast-deploy-apply status` diagnostics, and exit non-zero (triggering GitHub Actions failure notification).
9. **Prune on success:** Retain the newest 5 releases (always preserving `current` and `previous_release_id`) and delete older releases plus any venv in `venvs/` not referenced by a retained release. In-flight oneshot pollers/backups continue using their open release/venv uninterrupted.

### Migration & Layout Alignment
- `infra/deploy/setup.sh` migrates an existing VM cleanly: if `/opt/forecast-data/app` is a real directory, it stages `releases/bootstrap` + content-addressed venv, swaps `current -> releases/bootstrap`, replaces `app` and `venv` with compatibility symlinks, and installs the root-owned helper and `sudoers` rule.
- `infra/forecast-data/{systemd/*.service,lib.sh,setup.sh}` are updated to use `/opt/forecast-data/current` and `/opt/forecast-data/current/venv` as the single canonical layout (keeping `app`/`venv` symlinks for compatibility) so fresh disaster-recovery bootstraps match auto-deploy identically.

## 4. Architecture & Module DAG

All Python code under `infra/deploy/forecast_deploy/` uses **Python 3.12 stdlib only** (zero third-party deps, runs directly under system `/usr/bin/python3`). Strict one-way DAG:

```mermaid
flowchart TD
  CLI["cli.py (unprivileged deploy/rollback CLI)"] --> DEP["deployer.py"]
  ACLI["apply_cli.py (root helper CLI)"] --> APP["apply_release.py"]
  DEP --> VAL["unit_validator.py"]
  DEP --> BND["boundaries.py"]
  DEP --> MOD["models.py"]
  APP --> VAL
  APP --> BND
  APP --> MOD
  VAL --> MOD
  BND --> MOD
```

## 5. Module Interfaces

| Module | Key Types & Public API | Responsibility |
|---|---|---|
| `models.py` | Frozen dataclasses: `ReleaseId` (regex-validated), `DeployPaths` (derived properties for `releases_dir`, `venvs_dir`, `current_link`, `lock_file`), `ReleaseMetadata`, `UnitFile`, `HealthConfig`, `HealthOutcome`, `ApplySummary`, `DeployOutcome` | Immutable domain types; invalid release IDs, path traversals, or non-positive timeouts are impossible to construct |
| `unit_validator.py` | `validate_release_units(systemd_dir: Path) -> tuple[UnitFile, ...]`, `validate_config_env(raw: str) -> tuple[str, str]`, `render_config_env(bucket_uri: str, data_dir: str) -> str` | Pure allowlist parser & security invariant enforcement for `.service`/`.timer` units and `config.env` |
| `boundaries.py` | Protocols: `CommandRunner`, `HttpClient`, `Clock`; stdlib concrete adapters: `SubprocessRunner`, `UrllibHttpClient`, `SystemClock`; `atomic_symlink_swap(target: str, link: Path)`, `atomic_write_text(path: Path, text: str, mode: int)` | All external I/O boundaries isolated for hand-written fakes in tests |
| `apply_release.py` | `ReleaseActivator(paths, runner, systemd_dir, config_env_path).activate(release_id) -> ApplySummary`, `.status() -> str` | Root-side activation: validate release & units, atomic symlink swap, sync systemd units & `config.env`, `daemon-reload`, enable/start timers, restart web, read-only status/journal tail |
| `deployer.py` | `Deployer(paths, runner, http_client, clock, apply_cmd, health_cfg, keep_releases).deploy(source_dir, sha) -> DeployOutcome`, `.rollback(target_id=None) -> DeployOutcome`, `.list_releases() -> tuple[str, ...]` | Unprivileged orchestration: `flock`, pre-flight validate, stage release, content-addressed venv, smoke test, privileged activate, `/api/health` polling, auto-rollback, pruning |
| `cli.py` | `main(argv=None) -> int` (`deploy --source <dir> --sha <sha>`, `rollback [--to <id>]`, `list-releases`) | Thin unprivileged CLI called by `.github/workflows/deploy.yml` |
| `apply_cli.py` | `main(argv=None) -> int` (`activate <release_id>`, `status`) | Thin root-side CLI invoked via `/usr/local/libexec/forecast-deploy-apply` |
| `infra/deploy/setup.sh` | `sudo bash infra/deploy/setup.sh` | Idempotent one-time VM setup: `forecast-deploy` user (`700` home, `~/actions-runner/`), `/opt/forecast-data/{releases,venvs}` & legacy migration, install root-owned `/usr/local/lib/forecast-deploy` + `/usr/local/libexec/forecast-deploy-apply` + `visudo`-checked `/etc/sudoers.d/forecast-deploy` |
| `infra/deploy/deploy.yml.template` | Template copied once by owner to `.github/workflows/deploy.yml` | Hardened GitHub Actions workflow (`push: [main]` + owner `workflow_dispatch`, `[self-hosted, forecast-deploy]`) |

## 6. Boundary Test Plan (Red-Green-Refactor TDD, Hand-Written Fakes Only)

New suite `infra/deploy/tests/` (auto-discovered by `tools/run_tests.py` and added to `REQUIRED_SUITES`):

| Test File | Boundary & Security Test Cases |
|---|---|
| `test_models.py` | Valid/invalid `ReleaseId` (`..`, `/`, bad SHA, bad timestamp, `bootstrap`), `DeployPaths` derived properties, non-positive `HealthConfig` rejection |
| `test_unit_validator.py` | Valid service & timer set passes; rejects symlinked units, non-`forecast-data-*` filenames, missing `forecast-data-web.service`, wrong `User`/`Group`, missing `NoNewPrivileges`/`ProtectSystem=strict`/`ProtectHome`/`PrivateTmp`, extra `ReadWritePaths`, forbidden directives (`ExecStartPre`, `DynamicUser`, `AmbientCapabilities`), non-venv or `-c` `ExecStart`, `serve --host 0.0.0.0`, non-`FORECAST_*` `Environment=` (`LD_PRELOAD`, `PATH`), unknown `EnvironmentFile`, timer targeting missing service; validates `config.env` parsing/rendering |
| `test_apply_release.py` | Atomic symlink swap replaces existing target without gap; installs new/changed units and skips unchanged bytes; disables & removes obsolete `forecast-data-*` units while ignoring unrelated units (`sshd.service`); refreshes `config.env` preserving bucket URI and never touching `env`; restarts changed timers + web service; rejects path-traversal or invalid-unit release before touching `/etc/systemd/system` or `current`; `status()` returns systemctl + journal output |
| `test_deployer.py` | Happy-path deploy stages release, builds venv with `.ready` marker, runs smoke check, activates, polls `/api/health` until `{"status": "ok"}`, prunes old releases & unreferenced venvs; reuses existing `.ready` venv on unchanged `requirements.txt`; rebuilds incomplete venv missing `.ready`; smoke test failure aborts before calling `sudo` apply; `/api/health` timeout or HTTP 500 triggers automatic rollback to `previous_release_id`, verifies rollback health, captures diagnostics, and returns failure; first-ever deploy failure (no previous release) reports failure cleanly; concurrent lock contention fails cleanly; explicit `rollback()` restores previous or named release |
| `test_cli.py` | `cli.py` (`deploy`, `rollback`, `list-releases`) and `apply_cli.py` (`activate`, `status`) argument validation, exit codes (`0`/`1`/`2`), and structured output |
| `test_setup.py` | `bash -n` and `shellcheck -x` on `infra/deploy/setup.sh`; arg/root validation; validates real `infra/forecast-data/systemd/` units through `unit_validator.py`; validates `deploy.yml.template` invariants (no `pull_request*`, `forecast-deploy` runner label, `cancel-in-progress: false`, `contents: read`, owner gate on `workflow_dispatch`) |

## 7. One-Time Owner Setup (After Implementation PRs Merge)

Because the agent is prohibited from editing `.github/workflows/` and has no `sudo` on `agents-vm`, you run these steps **once**:

1. **Commit the workflow** (from your laptop):
   ```bash
   git pull origin main
   cp infra/deploy/deploy.yml.template .github/workflows/deploy.yml
   git add .github/workflows/deploy.yml && git commit -m "Add automatic deploy workflow" && git push origin main
   ```
2. **Install `forecast-deploy` & migrate `/opt/forecast-data`** (on `agents-vm` via IAP SSH as your OS Login user):
   ```bash
   git -C /tmp/forecast pull origin main
   sudo bash /tmp/forecast/infra/deploy/setup.sh
   ```
3. **Register the `forecast-deploy` runner** (once; get `<TOKEN>` from GitHub Repo Settings → Actions → Runners → New self-hosted runner → Linux — `setup.sh` pre-installs the runner binary in `~forecast-deploy/actions-runner/`):
   ```bash
   sudo -iu forecast-deploy
   cd ~/actions-runner && ./config.sh --url https://github.com/wlindley/forecast --token <TOKEN> --name forecast-deploy --labels forecast-deploy --unattended
   exit
   sudo bash -c 'cd /home/forecast-deploy/actions-runner && ./svc.sh install forecast-deploy && ./svc.sh start'
   ```
   *(Unlike `forecast-agent`, `forecast-deploy` needs no `agy` or dbus keyring, so `svc.sh` works directly; Ops Agent automatically ships `~forecast-deploy/actions-runner/_diag/*.log` to Cloud Logging via its existing `/home/*/actions-runner/_diag/*.log` glob.)*
4. **Verify:** Run the `deploy` workflow manually via GitHub Actions → **Run workflow** (`workflow_dispatch`) and confirm a green run and healthy `/api/health`.

## 8. Incremental Delivery Plan (≤ 200 LOC / Commit)

1. `models.py` + `unit_validator.py` + `test_models.py` + `test_unit_validator.py`: immutable domain types and strict systemd/`config.env` allowlist validator.
2. `boundaries.py` + `apply_release.py` + `apply_cli.py` + `fakes.py` + `test_apply_release.py`: root-side atomic activator, unit sync, and status command.
3. `deployer.py` + `cli.py` + `test_deployer.py` + `test_cli.py`: unprivileged staging, content-addressed venvs, smoke check, `/api/health` polling, auto-rollback, and pruning.
4. `infra/deploy/{setup.sh,deploy.yml.template,README.md}` + `test_setup.py` + `tools/run_tests.py`: VM installer, workflow template, security invariant tests, and docs.
5. `infra/forecast-data/{systemd/*.service,lib.sh,setup.sh,README.md,tests/*}`: align canonical `/opt/forecast-data/current` paths + compatibility symlinks so fresh VM setup and auto-deploy share one layout.
