#!/usr/bin/env bash
# Idempotent setup for the isolated `forecast-data` pipeline on `agents-vm`.
#
# Usage: sudo bash infra/forecast-data/setup.sh gs://<bucket>[/prefix]
# Idempotent: safe to re-run after `git pull`; preserves `/etc/forecast-data/env`.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${HERE}/../.." && pwd)
# shellcheck source=lib.sh
source "${HERE}/lib.sh"

SERVICE_USER=forecast-data
DATA_DIR=/var/lib/forecast-data
CONFIG_DIR=/etc/forecast-data
APP_DIR=/opt/forecast-data/app
VENV_DIR=/opt/forecast-data/venv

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
  dpkg -s python3-venv >/dev/null 2>&1 || missing+=(python3-venv)
  command -v rsync >/dev/null 2>&1 || missing+=(rsync)
  if [[ ${#missing[@]} -gt 0 ]]; then
    apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -yq "${missing[@]}"
  fi
}

ensure_user() {
  if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --user-group --home-dir "${DATA_DIR}" --no-create-home \
      --shell /usr/sbin/nologin "${SERVICE_USER}"
    log "created system user ${SERVICE_USER}"
  fi
}

ensure_dirs() {
  install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 750 "${DATA_DIR}"
  install -d -o root -g "${SERVICE_USER}" -m 750 "${CONFIG_DIR}"
  install -d -o root -g root -m 755 /opt/forecast-data "${APP_DIR}"
  # Preserve an existing /etc/forecast-data/env containing NZ_EMI_API_KEY.
  if [[ ! -f ${CONFIG_DIR}/env ]]; then
    install -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 600 /dev/null "${CONFIG_DIR}/env"
  else
    chown "${SERVICE_USER}:${SERVICE_USER}" "${CONFIG_DIR}/env"
    chmod 600 "${CONFIG_DIR}/env"
  fi
}

write_config() {
  local bucket_uri=$1
  render_config_env "${bucket_uri}" "${DATA_DIR}" |
    install -o root -g "${SERVICE_USER}" -m 640 /dev/stdin "${CONFIG_DIR}/config.env"
}

install_app() {
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${REPO_ROOT}/forecast_data" "${REPO_ROOT}/requirements.txt" "${APP_DIR}/"
  chown -R root:"${SERVICE_USER}" "${APP_DIR}"
  chmod -R a+rX,go-w "${APP_DIR}"
  if [[ ! -x ${VENV_DIR}/bin/python ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/pip" install --quiet --upgrade -r "${APP_DIR}/requirements.txt"
}

install_systemd() {
  local unit
  for unit in "${HERE}"/systemd/*.service "${HERE}"/systemd/*.timer; do
    install -o root -g root -m 644 "${unit}" "/etc/systemd/system/$(basename "${unit}")"
  done
  systemctl daemon-reload
  for unit in forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
              forecast-data-reconcile.timer forecast-data-backup.timer; do
    systemctl enable --now "${unit}"
  done
  if [[ -f ${APP_DIR}/forecast_data/web/app.py ]]; then
    systemctl enable --now forecast-data-web.service
    systemctl restart forecast-data-web.service
  fi
}

main() {
  parse_args "$@"
  require_root || exit 1
  local bucket_uri
  bucket_uri=$(normalize_bucket_uri "$1")
  ensure_packages
  ensure_user
  ensure_dirs
  write_config "${bucket_uri}"
  install_app
  install_systemd
  log "done. Timers active; backup bucket=${bucket_uri}."
}

main "$@"
