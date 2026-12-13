#!/usr/bin/env bash
# Idempotent host isolation setup for `forecast-backtest` on `agents-vm`.
#
# Usage: sudo bash infra/forecast-backtest/setup.sh gs://<bucket>[/prefix]
# Creates the dedicated non-sudo `forecast-backtest` system user (`700` home),
# grants read-only `forecast-data-ro` ACLs on `/var/lib/forecast-data/{parquet,state.sqlite}`
# without exposing `/etc/forecast-data/env`, provisions `/var/lib/forecast-backtest/{runs,artifacts}`
# and `/etc/forecast-backtest/config.env`, installs `forecast-backtest.slice` and the
# hardened `forecast-backtest-runner.service`, and downloads the GitHub Actions runner binary.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${HERE}/lib.sh"

SERVICE_USER=forecast-backtest
DATA_USER=forecast-data
DATA_RO_GROUP=forecast-data-ro
DATA_DIR=/var/lib/forecast-data
BACKTEST_DIR=/var/lib/forecast-backtest
CONFIG_DIR=/etc/forecast-backtest
HOME_DIR=/home/forecast-backtest

parse_args() {
  if [[ $# -ne 1 ]]; then
    log "usage: setup.sh gs://<bucket>[/prefix]"
    exit 2
  fi
  if ! valid_bucket_uri "$1"; then
    log "error: invalid GCS bucket URI '$1' (expected gs://<bucket>[/prefix])"
    exit 2
  fi
}

ensure_packages() {
  local missing=()
  command -v setfacl >/dev/null 2>&1 || missing+=(acl)
  command -v curl >/dev/null 2>&1 || missing+=(curl)
  command -v rsync >/dev/null 2>&1 || missing+=(rsync)
  dpkg -s python3-venv >/dev/null 2>&1 || missing+=(python3-venv)
  if [[ ${#missing[@]} -gt 0 ]]; then
    apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -yq "${missing[@]}"
  fi
}

ensure_user_and_groups() {
  if ! getent group "${DATA_RO_GROUP}" >/dev/null 2>&1; then
    groupadd --system "${DATA_RO_GROUP}"
    log "created system group ${DATA_RO_GROUP}"
  fi
  if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --user-group --create-home --home-dir "${HOME_DIR}" \
      --shell /bin/bash "${SERVICE_USER}"
    log "created system user ${SERVICE_USER}"
  fi
  usermod -aG "${DATA_RO_GROUP}" "${SERVICE_USER}"
}

ensure_dirs() {
  local home
  home=$(getent passwd "${SERVICE_USER}" | cut -d: -f6)
  chmod 700 "${home}"
  chown "${SERVICE_USER}:${SERVICE_USER}" "${home}"
  install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 700 "${home}/actions-runner"
  install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 750 \
    "${BACKTEST_DIR}" "${BACKTEST_DIR}/runs" "${BACKTEST_DIR}/artifacts"
  install -d -o root -g "${SERVICE_USER}" -m 750 "${CONFIG_DIR}"
}

grant_data_readonly() {
  if [[ ! -d ${DATA_DIR} ]]; then
    log "warning: ${DATA_DIR} does not exist yet; re-run setup.sh after infra/forecast-data/setup.sh"
    return 0
  fi
  # Why POSIX ACLs: grant read-only access to forecast-data-ro without changing
  # forecast-data:forecast-data ownership or exposing .gcloud or /etc/forecast-data.
  setfacl -m "g:${DATA_RO_GROUP}:rx" "${DATA_DIR}"
  if [[ ! -d ${DATA_DIR}/parquet ]] && id -u "${DATA_USER}" >/dev/null 2>&1; then
    install -d -o "${DATA_USER}" -g "${DATA_USER}" -m 750 "${DATA_DIR}/parquet"
  fi
  if [[ -d ${DATA_DIR}/parquet ]]; then
    setfacl -R -m "g:${DATA_RO_GROUP}:rX" "${DATA_DIR}/parquet"
    setfacl -R -d -m "g:${DATA_RO_GROUP}:rX" "${DATA_DIR}/parquet"
  fi
  local db_file
  for db_file in "${DATA_DIR}/state.sqlite" "${DATA_DIR}/state.sqlite-wal" "${DATA_DIR}/state.sqlite-shm"; do
    if [[ -f ${db_file} ]]; then
      setfacl -m "g:${DATA_RO_GROUP}:r" "${db_file}"
    fi
  done
}

write_config() {
  local bucket_uri=$1
  render_config_env "${bucket_uri}" "${DATA_DIR}" "${BACKTEST_DIR}" |
    install -o root -g "${SERVICE_USER}" -m 640 /dev/stdin "${CONFIG_DIR}/config.env"
}

install_runner_tarball() {
  local url=$1 sha=$2 runner_dir=$3
  # Why: download, verify, and extract unprivileged so root never writes inside a user-owned dir.
  runuser -u "${SERVICE_USER}" -- bash -euo pipefail -s -- "${url}" "${sha}" "${runner_dir}" <<'EOF'
tarball=$(mktemp)
trap 'rm -f "${tarball}"' EXIT
curl -fsSL -o "${tarball}" "$1"
printf '%s  %s\n' "$2" "${tarball}" | sha256sum -c - >/dev/null
tar -xzf "${tarball}" -C "$3"
EOF
}

ensure_runner() {
  local runner_dir=$1 arch resolved url sha
  if [[ -x ${runner_dir}/config.sh ]]; then
    return 0
  fi
  arch=$(runner_arch "$(uname -m)")
  if ! resolved=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest | parse_runner_release "${arch}"); then
    log "error: failed to resolve actions-runner release asset for ${arch}"
    return 1
  fi
  IFS=$'\t' read -r url sha <<<"${resolved}"
  install_runner_tarball "${url}" "${sha}" "${runner_dir}"
  log "installed GitHub Actions runner into ${runner_dir}"
}

sync_runner_path() {
  local runner_dir=$1 current="" updated
  [[ -f ${runner_dir}/.path ]] || return 0
  current=$(tr -d '\r\n' <"${runner_dir}/.path")
  updated=$(render_runner_path "${current}")
  # Why: run unprivileged so root never writes inside a user-owned dir.
  runuser -u "${SERVICE_USER}" -- bash -euo pipefail -s -- "${runner_dir}/.path" "${updated}" <<'EOF'
printf '%s\n' "$2" >"$1"
EOF
}

install_systemd() {
  local runner_dir=$1
  local slice_src="${HERE}/systemd/forecast-backtest.slice"
  local tmpl_src="${HERE}/systemd/forecast-backtest-runner.service.template"
  validate_slice_file "${slice_src}"
  install -o root -g root -m 644 "${slice_src}" /etc/systemd/system/forecast-backtest.slice
  render_runner_service "${tmpl_src}" "${runner_dir}" |
    install -o root -g root -m 644 /dev/stdin /etc/systemd/system/forecast-backtest-runner.service
  systemctl daemon-reload
  systemctl enable forecast-backtest-runner.service
  if [[ -s ${runner_dir}/.runner ]]; then
    systemctl restart forecast-backtest-runner.service
  fi
}

main() {
  parse_args "$@"
  require_root || exit 1
  local bucket_uri home runner_dir
  bucket_uri=$(normalize_bucket_uri "$1")
  ensure_packages
  ensure_user_and_groups
  ensure_dirs
  grant_data_readonly
  write_config "${bucket_uri}"
  home=$(getent passwd "${SERVICE_USER}" | cut -d: -f6)
  runner_dir="${home}/actions-runner"
  ensure_runner "${runner_dir}"
  sync_runner_path "${runner_dir}"
  install_systemd "${runner_dir}"
  log "$(next_step_message "${runner_dir}")"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
