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
DEPLOY_USER=forecast-deploy
DATA_DIR=/var/lib/forecast-data
CONFIG_DIR=/etc/forecast-data
ROOT_DIR=/opt/forecast-data
CURRENT_LINK=/opt/forecast-data/current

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
  install -d -o root -g root -m 755 "${ROOT_DIR}" "${ROOT_DIR}/releases" "${ROOT_DIR}/venvs"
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

_ensure_bootstrap_venv() {
  local req_file=$1 venv_dir=$2
  if [[ -f ${venv_dir}/.ready ]]; then
    return 0
  fi
  rm -rf "${venv_dir}"
  python3 -m venv "${venv_dir}"
  "${venv_dir}/bin/pip" install --quiet --upgrade -r "${req_file}"
  printf 'ok\n' >"${venv_dir}/.ready"
}

_activate_bootstrap_symlinks() {
  ln -sfn releases/bootstrap "${ROOT_DIR}/.current.tmp"
  mv -Tf "${ROOT_DIR}/.current.tmp" "${CURRENT_LINK}"
  if [[ -d ${ROOT_DIR}/app && ! -L ${ROOT_DIR}/app ]]; then rm -rf "${ROOT_DIR}/app"; fi
  if [[ -d ${ROOT_DIR}/venv && ! -L ${ROOT_DIR}/venv ]]; then rm -rf "${ROOT_DIR}/venv"; fi
  ln -sfn current "${ROOT_DIR}/app"
  ln -sfn current/venv "${ROOT_DIR}/venv"
}

install_app() {
  local req_hash rel_dir venv_dir owner_spec
  req_hash=$(sha256sum "${REPO_ROOT}/requirements.txt" | cut -c1-16)
  rel_dir="${ROOT_DIR}/releases/bootstrap"
  venv_dir="${ROOT_DIR}/venvs/${req_hash}"
  mkdir -p "${rel_dir}/infra/forecast-data/systemd"
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${REPO_ROOT}/forecast_data" "${REPO_ROOT}/forecast_common" "${REPO_ROOT}/forecasting" \
    "${REPO_ROOT}/requirements.txt" "${rel_dir}/"
  rsync -a --delete "${HERE}/systemd/" "${rel_dir}/infra/forecast-data/systemd/"
  _ensure_bootstrap_venv "${rel_dir}/requirements.txt" "${venv_dir}"
  ln -sfn "../../venvs/${req_hash}" "${rel_dir}/venv"
  printf '{"release_id":"bootstrap","sha":"bootstrap","deployed_at_utc":"%s","req_hash":"%s","units":[]}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${req_hash}" >"${rel_dir}/release.json"
  owner_spec="root:${SERVICE_USER}"
  if id -u "${DEPLOY_USER}" >/dev/null 2>&1; then
    owner_spec="${DEPLOY_USER}:${DEPLOY_USER}"
  fi
  chown -R "${owner_spec}" "${ROOT_DIR}/releases" "${ROOT_DIR}/venvs"
  chmod -R a+rX,go-w "${rel_dir}" "${venv_dir}"
  _activate_bootstrap_symlinks
}

install_systemd() {
  local unit
  for unit in "${HERE}"/systemd/*.service "${HERE}"/systemd/*.timer; do
    install -o root -g root -m 644 "${unit}" "/etc/systemd/system/$(basename "${unit}")"
  done
  systemctl daemon-reload
  for unit in forecast-data-poll-nz.timer forecast-data-poll-heatpump.timer \
              forecast-data-forecast.timer forecast-data-promote.timer \
              forecast-data-reconcile.timer forecast-data-backup.timer; do
    systemctl enable --now "${unit}"
  done
  if [[ -f ${CURRENT_LINK}/forecast_data/web/app.py ]]; then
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
