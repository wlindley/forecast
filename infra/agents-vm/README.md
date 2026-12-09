# agents-vm: host setup for the self-hosted agent runners

Scripts that turn a fresh Ubuntu 24.04 GCE VM (`agents-vm`, `us-west1`) into
a host for one or more isolated agents. Design: [`docs/design/issue-1.md`](../../docs/design/issue-1.md) §5 and §7.

## Usage (you, over IAP SSH)
```bash
git clone https://github.com/wlindley/forecast.git /tmp/forecast
sudo bash /tmp/forecast/infra/agents-vm/bootstrap.sh              # host: packages, gh, auto-upgrades, Ops Agent
sudo bash /tmp/forecast/infra/agents-vm/add-agent.sh forecast-agent  # one isolated user per agent
```
Then follow design §7 step 8 (sign `agy` in, register the runner) as the agent user.
Both scripts are idempotent: `git pull` and re-run them to apply changes,
repair permissions, or update `agy`.

| File | Purpose |
|---|---|
| `bootstrap.sh` | Base packages (git, jq, python3, `gh`, dbus/gnome-keyring for `agy`'s sign-in), unattended upgrades, Google Cloud Ops Agent + `ops-agent-config.yaml` |
| `add-agent.sh <name>` | Non-sudo user with a private home (700): `~/actions-runner/`, `~/logs/agent-runs/` (7-day local expiry), a fallback `systemd --user` runner unit (not enabled), lingering, and `agy` in `~/.local/bin` |
| `ops-agent-config.yaml` | Ships `/home/*/logs/agent-runs/*.json` (log `agent-runs`) and runner `_diag` logs (log `runner-diag`) to Cloud Logging |
| `lib.sh` | Pure helpers shared by the scripts |

Reading logs from your laptop:
```bash
gcloud logging read 'logName:"agent-runs"' --freshness=1d --limit=20
```

## Maintainer notes
- **Tests:** `python3 tools/run_tests.py infra/agents-vm/tests`. They run
  without root and cover everything that happens before a host change:
  `bash -n`, `shellcheck -x` (explicitly skipped if not installed;
  `pip install shellcheck-py`), argument and root validation, `lib.sh` helpers,
  and the Ops Agent config. The host-changing steps are verified by running the
  scripts on the VM and by the manual `.github/workflows/agy-smoke.yml` workflow.
- **Invariants:** agent users never get sudo, so a runner can't change its
  own host; only these scripts (run by you) do. Agent names are validated
  (`^[a-z][a-z0-9-]{0,31}$`) because they become user names and paths.
  Log globs cover every agent home, so a new agent needs no config change.
- **Known risk:** the runner's system service may not see the user's dbus
  keyring. If `agy-smoke` fails with "authentication required", enable the
  fallback unit as the agent user:
  `systemctl --user enable --now actions-runner` (instead of `svc.sh`).
