#!/usr/bin/env bash
# Idempotent one-time setup for automatic `forecast-data` deploys on `agents-vm`.
#
# Usage: sudo bash infra/deploy/setup.sh
# Creates the isolated non-sudo `forecast-deploy` user, migrates a legacy
# `/opt/forecast-data/{app,venv}` install to `/opt/forecast-data/{releases,venvs,current}`,
# installs the immutable root-owned `forecast-deploy-apply` helper, and writes a
# `visudo`-validated `/etc/sudoers.d/forecast-deploy` policy.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${HERE}/../.." && pwd)
DEPLOY_USER=forecast-deploy
ROOT_DIR=/opt/forecast-data
LIB_DIR=/usr/local/lib/forecast-deploy
APPLY_BIN=/usr/local/libexec/forecast-deploy-apply
SUDOERS_FILE=/etc/sudoers.d/forecast-deploy

log() { printf '[forecast-deploy] %s\n' "$*" >&2; }

parse_args() {
  if [[ $# -ne 0 ]]; then
    log "usage: setup.sh"
    exit 2
  fi
}

require_root() {
  if [[ ${EUID} -ne 0 ]]; then
    log "error: must be run as root (use sudo)"
    exit 1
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
  if ! id -u "${DEPLOY_USER}" >/dev/null 2>&1; then
    useradd --create-home --user-group --shell /bin/bash "${DEPLOY_USER}"
    log "created user ${DEPLOY_USER}"
  fi
  local home
  home=$(getent passwd "${DEPLOY_USER}" | cut -d: -f6)
  chmod 700 "${home}"
  install -d -o "${DEPLOY_USER}" -g "${DEPLOY_USER}" -m 700 "${home}/actions-runner"
}

ensure_dirs() {
  install -d -o root -g root -m 755 "${ROOT_DIR}"
  install -d -o "${DEPLOY_USER}" -g "${DEPLOY_USER}" -m 755 "${ROOT_DIR}/releases" "${ROOT_DIR}/venvs"
  if [[ ! -f ${ROOT_DIR}/.deploy.lock ]]; then
    install -o "${DEPLOY_USER}" -g "${DEPLOY_USER}" -m 644 /dev/null "${ROOT_DIR}/.deploy.lock"
  else
    chown "${DEPLOY_USER}:${DEPLOY_USER}" "${ROOT_DIR}/.deploy.lock"
    chmod 644 "${ROOT_DIR}/.deploy.lock"
  fi
}

migrate_legacy_layout() {
  if [[ -L ${ROOT_DIR}/current || ! -d ${ROOT_DIR}/app || -L ${ROOT_DIR}/app ]]; then
    return 0
  fi
  local req_file="${ROOT_DIR}/app/requirements.txt"
  [[ -f ${req_file} ]] || req_file="${REPO_ROOT}/requirements.txt"
  local req_hash rel_dir venv_dir
  req_hash=$(sha256sum "${req_file}" | cut -c1-16)
  rel_dir="${ROOT_DIR}/releases/bootstrap"
  venv_dir="${ROOT_DIR}/venvs/${req_hash}"
  mkdir -p "${rel_dir}/infra/forecast-data/systemd"
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${ROOT_DIR}/app/forecast_data" "${req_file}" "${rel_dir}/"
  rsync -a --delete "${REPO_ROOT}/infra/forecast-data/systemd/" "${rel_dir}/infra/forecast-data/systemd/"
  if [[ ! -f ${venv_dir}/.ready ]]; then
    rm -rf "${venv_dir}"
    if [[ -d ${ROOT_DIR}/venv && ! -L ${ROOT_DIR}/venv ]]; then
      cp -a "${ROOT_DIR}/venv" "${venv_dir}"
    else
      python3 -m venv "${venv_dir}"
      "${venv_dir}/bin/pip" install --quiet -r "${req_file}"
    fi
    printf 'ok\n' >"${venv_dir}/.ready"
  fi
  ln -sfn "../../venvs/${req_hash}" "${rel_dir}/venv"
  printf '{"release_id":"bootstrap","sha":"bootstrap","deployed_at_utc":"%s","req_hash":"%s","units":[]}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${req_hash}" >"${rel_dir}/release.json"
  chown -R "${DEPLOY_USER}:${DEPLOY_USER}" "${rel_dir}" "${venv_dir}"
  chmod -R a+rX,go-w "${rel_dir}" "${venv_dir}"
  ln -sfn releases/bootstrap "${ROOT_DIR}/.current.tmp"
  mv -Tf "${ROOT_DIR}/.current.tmp" "${ROOT_DIR}/current"
  mv "${ROOT_DIR}/app" "${ROOT_DIR}/.legacy-app"
  ln -sfn current "${ROOT_DIR}/app"
  if [[ -d ${ROOT_DIR}/venv && ! -L ${ROOT_DIR}/venv ]]; then
    mv "${ROOT_DIR}/venv" "${ROOT_DIR}/.legacy-venv"
  fi
  ln -sfn current/venv "${ROOT_DIR}/venv"
  log "migrated legacy /opt/forecast-data/{app,venv} to releases/bootstrap"
}

install_helper() {
  install -d -o root -g root -m 755 "${LIB_DIR}" /usr/local/libexec
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${HERE}/forecast_deploy" "${LIB_DIR}/"
  chown -R root:root "${LIB_DIR}"
  chmod -R a+rX,go-w "${LIB_DIR}"
  # Why: `-I` isolates Python from PYTHONPATH/PYTHON* env vars when invoked via sudo.
  cat <<'EOF' | install -o root -g root -m 755 /dev/stdin "${APPLY_BIN}"
#!/usr/bin/python3 -I
import sys
sys.path.insert(0, "/usr/local/lib/forecast-deploy")
from forecast_deploy.apply_cli import main
raise SystemExit(main())
EOF
}

install_sudoers() {
  local tmp
  tmp=$(mktemp)
  cat <<EOF >"${tmp}"
Defaults:${DEPLOY_USER} !requiretty
Defaults:${DEPLOY_USER} env_reset
${DEPLOY_USER} ALL=(root) NOPASSWD: ${APPLY_BIN} activate *
${DEPLOY_USER} ALL=(root) NOPASSWD: ${APPLY_BIN} status
EOF
  if ! visudo -cf "${tmp}" >/dev/null; then
    rm -f "${tmp}"
    return 1
  fi
  install -o root -g root -m 0440 "${tmp}" "${SUDOERS_FILE}"
  rm -f "${tmp}"
}

sync_active_release() {
  if [[ -L ${ROOT_DIR}/current && -f /etc/forecast-data/config.env ]]; then
    local active
    active=$(basename "$(readlink "${ROOT_DIR}/current")")
    "${APPLY_BIN}" activate "${active}" >/dev/null
    rm -rf "${ROOT_DIR}/.legacy-app" "${ROOT_DIR}/.legacy-venv"
    log "activated ${active} and aligned systemd units"
  fi
}

main() {
  parse_args "$@"
  require_root
  ensure_packages
  ensure_user
  ensure_dirs
  migrate_legacy_layout
  install_helper
  install_sudoers
  sync_active_release
  log "done. Next: register the GitHub runner under ${DEPLOY_USER} (see infra/deploy/README.md)."
}

main "$@"
