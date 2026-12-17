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

swap_fstab_entry() {
  local swapfile=${1:-/swapfile}
  printf '%s none swap sw 0 0\n' "${swapfile}"
}

swap_sysctl_config() {
  printf 'vm.swappiness=10\n'
}

ensure_fstab_entry() {
  local fstab_file=$1 entry=$2
  if [[ -f ${fstab_file} ]] && grep -Fqx "${entry}" "${fstab_file}"; then
    return 0
  fi
  printf '%s\n' "${entry}" >>"${fstab_file}"
}

runner_restart_dropin() {
  cat <<'EOF'
[Unit]
StartLimitIntervalSec=300
StartLimitBurst=10

[Service]
Restart=always
RestartSec=10
EOF
}

resolve_runner_service_unit() {
  local runner_dir=$1 systemd_dir=${2:-/etc/systemd/system} unit=""
  if [[ -s ${runner_dir}/.service ]]; then
    unit=$(tr -d '\r\n' <"${runner_dir}/.service")
    if [[ ${unit} =~ ^actions\.runner\.[A-Za-z0-9._-]+\.service$ && -f ${systemd_dir}/${unit} ]]; then
      printf '%s\n' "${unit}"
      return 0
    fi
    return 1
  fi
  local candidate
  for candidate in "${systemd_dir}"/actions.runner.*.service; do
    [[ -f ${candidate} ]] || continue
    if grep -Fqx "WorkingDirectory=${runner_dir}" "${candidate}"; then
      basename "${candidate}"
      return 0
    fi
  done
  return 1
}

install_runner_restart_dropin() {
  local unit_name=$1 systemd_dir=${2:-/etc/systemd/system}
  if [[ ! ${unit_name} =~ ^actions\.runner\.[A-Za-z0-9._-]+\.service$ ]]; then
    return 1
  fi
  local dropin_dir="${systemd_dir}/${unit_name}.d"
  install -d -m 755 "${dropin_dir}"
  runner_restart_dropin >"${dropin_dir}/10-restart.conf"
  chmod 644 "${dropin_dir}/10-restart.conf"
}
