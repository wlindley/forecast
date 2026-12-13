#!/usr/bin/env bash

log() { printf '[agents-vm] %s\n' "$*" >&2; }

require_root() {
  if [[ ${EUID} -ne 0 ]]; then
    log "error: must be run as root (use sudo)"
    return 1
  fi
}

valid_agent_name() {
  [[ $1 =~ ^[a-z][a-z0-9-]{0,31}$ ]]
}

agent_tmpfiles_rule() {
  printf 'e %s/logs/agent-runs - - - 7d\n' "$1"
}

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
