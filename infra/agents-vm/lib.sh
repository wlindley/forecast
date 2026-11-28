#!/usr/bin/env bash
# Shared helpers for the agents-vm scripts. Source it; don't execute it.
#
# Consumer: `source lib.sh`, then call the functions below. All are pure
# (print or return a status) except `log`/`die`, which write to stderr.
# Maintainer: keep these free of side effects so tests can call them
# without root (see tests/test_lib.py).

log() { printf '[agents-vm] %s\n' "$*" >&2; }

die() { log "error: $*"; exit 1; }

# Fails (status 1) unless the effective user is root.
require_root() {
  if [[ ${EUID} -ne 0 ]]; then
    log "error: must be run as root (use sudo)"
    return 1
  fi
}

# Agent names become Linux user names and path segments, so allow only a
# conservative subset of useradd's rules: lowercase letter first, then
# lowercase letters, digits or hyphens, at most 32 characters.
valid_agent_name() {
  [[ $1 =~ ^[a-z][a-z0-9-]{0,31}$ ]]
}

# systemd-tmpfiles rule that deletes agent run logs older than 7 days.
# The Ops Agent has shipped them to Cloud Logging well before then.
agent_tmpfiles_rule() {
  printf 'e %s/logs/agent-runs - - - 7d\n' "$1"
}

# systemd --user unit for the GitHub runner. Fallback for when the runner's
# system service can't reach the user's keyring (design §7 step 9).
runner_user_unit() {
  cat <<EOF
[Unit]
Description=GitHub Actions runner (user service)
After=network-online.target

[Service]
WorkingDirectory=$1/actions-runner
ExecStart=$1/actions-runner/run.sh
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
EOF
}
