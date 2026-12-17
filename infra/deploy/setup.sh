#!/usr/bin/env bash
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
  command -v curl >/dev/null 2>&1 || missing+=(curl)
  if [[ ${#missing[@]} -gt 0 ]]; then
    apt-get update -q
    DEBIAN_FRONTEND=noninteractive apt-get install -yq "${missing[@]}"
  fi
}

# shellcheck disable=SC2120
runner_arch() {
  local machine=${1:-}
  [[ -n ${machine} ]] || machine=$(uname -m)
  case "${machine}" in
    x86_64) printf 'x64\n' ;;
    aarch64|arm64) printf 'arm64\n' ;;
    *) log "error: unsupported architecture '${machine}'"; return 1 ;;
  esac
}

parse_runner_release() {
  local arch=$1
  python3 -c '
import json, re, sys
arch = sys.argv[1]
pat = re.compile(rf"actions-runner-linux-{re.escape(arch)}-[0-9.]+\.tar\.gz")
for asset in json.load(sys.stdin).get("assets", ()):
    if pat.fullmatch(asset.get("name", "")):
        url = asset.get("browser_download_url", "")
        sha = (asset.get("digest") or "").removeprefix("sha256:")
        if url.startswith("https://github.com/actions/runner/releases/download/") and re.fullmatch(r"[0-9a-f]{64}", sha):
            print(f"{url}\t{sha}")
            raise SystemExit(0)
raise SystemExit(1)
' "${arch}"
}

install_runner_tarball() {
  local url=$1 sha=$2 runner_dir=$3
  runuser -u "${DEPLOY_USER}" -- bash -euo pipefail -s -- "${url}" "${sha}" "${runner_dir}" <<'EOF'
tarball=$(mktemp)
trap 'rm -f "${tarball}"' EXIT
curl -fsSL -o "${tarball}" "$1"
printf '%s  %s\n' "$2" "${tarball}" | sha256sum -c - >/dev/null
tar -xzf "${tarball}" -C "$3"
EOF
}

ensure_runner() {
  local home runner_dir arch resolved url sha
  home=$(getent passwd "${DEPLOY_USER}" | cut -d: -f6)
  runner_dir="${home}/actions-runner"
  if [[ -x ${runner_dir}/config.sh ]]; then
    return 0
  fi
  # shellcheck disable=SC2119
  arch=$(runner_arch)
  if ! resolved=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest | parse_runner_release "${arch}"); then
    log "error: failed to resolve actions-runner release asset for ${arch}"
    return 1
  fi
  IFS=$'\t' read -r url sha <<<"${resolved}"
  install_runner_tarball "${url}" "${sha}" "${runner_dir}"
  log "installed GitHub Actions runner into ${runner_dir}"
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

ensure_venv_pth() {
  local venv_dir=$1 target_dir=${2:-${ROOT_DIR}/current}
  local site_dir pth_file found=0
  for site_dir in "${venv_dir}"/lib/python*/site-packages; do
    [[ -d ${site_dir} ]] || continue
    found=1
    pth_file="${site_dir}/forecast_current.pth"
    printf '%s\n' "${target_dir}" >"${pth_file}"
    chmod 644 "${pth_file}"
  done
  [[ ${found} -eq 1 ]]
}

_ensure_migrated_venv() {
  local req_file=$1 venv_dir=$2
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
  ensure_venv_pth "${venv_dir}" "${ROOT_DIR}/current"
}

_swap_legacy_symlinks() {
  ln -sfn releases/bootstrap "${ROOT_DIR}/.current.tmp"
  mv -Tf "${ROOT_DIR}/.current.tmp" "${ROOT_DIR}/current"
  mv "${ROOT_DIR}/app" "${ROOT_DIR}/.legacy-app"
  ln -sfn current "${ROOT_DIR}/app"
  if [[ -d ${ROOT_DIR}/venv && ! -L ${ROOT_DIR}/venv ]]; then
    mv "${ROOT_DIR}/venv" "${ROOT_DIR}/.legacy-venv"
  fi
  ln -sfn current/venv "${ROOT_DIR}/venv"
}

migrate_legacy_layout() {
  if [[ -L ${ROOT_DIR}/current || ! -d ${ROOT_DIR}/app || -L ${ROOT_DIR}/app ]]; then
    return 0
  fi
  local req_file="${ROOT_DIR}/app/requirements.txt"
  [[ -f ${req_file} ]] || req_file="${REPO_ROOT}/requirements.txt"
  local req_hash rel_dir venv_dir pkg
  req_hash=$(sha256sum "${req_file}" | cut -c1-16)
  rel_dir="${ROOT_DIR}/releases/bootstrap"
  venv_dir="${ROOT_DIR}/venvs/${req_hash}"
  mkdir -p "${rel_dir}/infra/forecast-data/systemd"
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${ROOT_DIR}/app/forecast_data" "${req_file}" "${rel_dir}/"
  for pkg in forecast_common forecasting; do
    if [[ -d ${REPO_ROOT}/${pkg} ]]; then
      rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
        "${REPO_ROOT}/${pkg}" "${rel_dir}/"
    fi
  done
  rsync -a --delete "${REPO_ROOT}/infra/forecast-data/systemd/" "${rel_dir}/infra/forecast-data/systemd/"
  _ensure_migrated_venv "${req_file}" "${venv_dir}"
  ln -sfn "../../venvs/${req_hash}" "${rel_dir}/venv"
  printf '{"release_id":"bootstrap","sha":"bootstrap","deployed_at_utc":"%s","req_hash":"%s","units":[]}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${req_hash}" >"${rel_dir}/release.json"
  chown -R "${DEPLOY_USER}:${DEPLOY_USER}" "${rel_dir}" "${venv_dir}"
  chmod -R a+rX,go-w "${rel_dir}" "${venv_dir}"
  _swap_legacy_symlinks
  log "migrated legacy /opt/forecast-data/{app,venv} to releases/bootstrap"
}

install_helper() {
  install -d -o root -g root -m 755 "${LIB_DIR}" /usr/local/libexec
  rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "${HERE}/forecast_deploy" "${LIB_DIR}/"
  chown -R root:root "${LIB_DIR}"
  chmod -R a+rX,go-w "${LIB_DIR}"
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
    if [[ -d ${ROOT_DIR}/current/venv ]]; then
      ensure_venv_pth "${ROOT_DIR}/current/venv" "${ROOT_DIR}/current"
      chown "${DEPLOY_USER}:${DEPLOY_USER}" "${ROOT_DIR}"/current/venv/lib/python*/site-packages/forecast_current.pth
    fi
    "${APPLY_BIN}" activate "${active}" >/dev/null
    rm -rf "${ROOT_DIR}/.legacy-app" "${ROOT_DIR}/.legacy-venv"
    log "activated ${active} and aligned systemd units"
  fi
}

next_step_message() {
  local runner_dir=$1
  if [[ -f ${runner_dir}/.runner ]]; then
    printf 'done. GitHub runner already registered under %s.\n' "${DEPLOY_USER}"
  else
    printf 'done. Next: register the GitHub runner under %s (see infra/VM_SETUP.md).\n' "${DEPLOY_USER}"
  fi
}

main() {
  parse_args "$@"
  require_root
  ensure_packages
  ensure_user
  ensure_runner
  ensure_dirs
  migrate_legacy_layout
  install_helper
  install_sudoers
  sync_active_release
  local home
  home=$(getent passwd "${DEPLOY_USER}" | cut -d: -f6)
  log "$(next_step_message "${home}/actions-runner")"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
