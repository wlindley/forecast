#!/usr/bin/env bash
# Creates (or updates) one isolated agent user on the agents VM.
#
# Usage: sudo bash add-agent.sh <agent-name>     e.g. forecast-agent
# Idempotent: re-run it to repair permissions or update `agy`.
#
# Result: a non-sudo Linux user with a private home holding
#   ~/actions-runner/  (you register the GitHub runner here; design §7 step 8)
#   ~/logs/agent-runs/ (full agent output; shipped to Cloud Logging, 7-day local expiry)
#   ~/.config/systemd/user/actions-runner.service (fallback runner unit, not enabled)
#   ~/.local/bin/agy   (Antigravity CLI, via the official per-user installer)
# Lingering is enabled so the user's systemd/dbus session (and keyring)
# exists without an interactive login.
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
  install_agy "${name}" "${home}"
  log "done. Next: sign agy in and register the runner as ${name} (design §7 step 8)"
}

main "$@"
