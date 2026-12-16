#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

AGY_INSTALLER=https://antigravity.google/cli/install.sh

parse_args() {
  if [[ $# -ne 1 ]]; then
    log "usage: add-agent.sh <agent-name>"
    exit 2
  fi
  if ! valid_agent_name "$1"; then
    log "error: invalid agent name '$1' (lowercase letter, then [a-z0-9-], max 32)"
    exit 2
  fi
}

ensure_user() {
  local name=$1
  if ! id -u "${name}" >/dev/null 2>&1; then
    useradd --create-home --user-group --shell /bin/bash "${name}"
    log "created user ${name}"
  fi
}

ensure_dirs() {
  local name=$1 home=$2 dir
  chmod 700 "${home}"
  for dir in actions-runner logs logs/agent-runs .config .config/systemd .config/systemd/user; do
    install -d -o "${name}" -g "${name}" -m 700 "${home}/${dir}"
  done
}

write_units() {
  local name=$1 home=$2
  agent_tmpfiles_rule "${home}" >"/etc/tmpfiles.d/agent-${name}.conf"
  runner_user_unit "${home}" |
    install -o "${name}" -g "${name}" -m 644 /dev/stdin \
      "${home}/.config/systemd/user/actions-runner.service"
  loginctl enable-linger "${name}"
}

configure_runner_restart() {
  local home=$1 runner_dir="${1}/actions-runner" unit=""
  if ! unit=$(resolve_runner_service_unit "${runner_dir}"); then
    log "no installed actions.runner service found under ${runner_dir}; re-run after ./svc.sh install"
    return 0
  fi
  install_runner_restart_dropin "${unit}"
  systemctl daemon-reload
  systemctl enable "${unit}" >/dev/null 2>&1 || true
  if systemctl is-failed --quiet "${unit}"; then
    systemctl reset-failed "${unit}"
    systemctl start "${unit}"
  elif ! systemctl is-active --quiet "${unit}" && [[ -s ${runner_dir}/.runner ]]; then
    systemctl start "${unit}"
  fi
  log "configured auto-restart drop-in for ${unit}"
}

install_agy() {
  local name=$1 home=$2
  runuser -l "${name}" -c "curl -fsSL ${AGY_INSTALLER} | bash"
  log "agy: $(runuser -u "${name}" -- "${home}/.local/bin/agy" --version || echo 'not runnable')"
}

main() {
  parse_args "$@"
  require_root || exit 1
  local name=$1 home
  ensure_user "${name}"
  home=$(getent passwd "${name}" | cut -d: -f6)
  ensure_dirs "${name}" "${home}"
  write_units "${name}" "${home}"
  configure_runner_restart "${home}"
  install_agy "${name}" "${home}"
  log "done. Next: sign agy in and register the runner as ${name} (see infra/VM_SETUP.md)"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
