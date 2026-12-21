#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

compute_app_version() {
  local dist_dir=${1:-site/dist}
  find "${dist_dir}" -type f ! -path "${dist_dir}/data/*" -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 sha256sum \
    | sha256sum \
    | cut -c1-16
}

build_full() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local write_history_dir="${RUNNER_TEMP}/status-data-write"
  local trigger_name="${TRIGGER_NAME:-workflow_dispatch}"
  local git_sha="${GIT_SHA:-$(git rev-parse HEAD)}"
  local app_version

  pip install -r requirements.txt
  npm --prefix site ci --no-audit --no-fund
  npm --prefix site run build
  app_version="$(compute_app_version site/dist)"

  fetch_status_data "${history_dir}"
  overlay_status_active "${history_dir}"
  rm -rf "${write_history_dir}"
  mkdir -p "${write_history_dir}"
  python3 -m status_page build \
    --repo-dir . \
    --out-dir site/dist \
    --history-dir "${history_dir}" \
    --write-history-dir "${write_history_dir}" \
    --trigger "${trigger_name}" \
    --app-version "${app_version}"
  python3 -m status_page validate --out-dir site/dist
  push_status_data "${write_history_dir}" "Update status-page history (${trigger_name}: ${git_sha})"
  touch site/dist/.nojekyll
}

build_fast() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local trigger_name="${TRIGGER_NAME:-schedule}"
  local app_version

  npm --prefix site ci --no-audit --no-fund
  npm --prefix site run build
  app_version="$(compute_app_version site/dist)"

  fetch_status_data "${history_dir}"
  overlay_status_active "${history_dir}"
  python3 -m status_page build \
    --repo-dir . \
    --out-dir site/dist \
    --history-dir "${history_dir}" \
    --trigger "${trigger_name}" \
    --app-version "${app_version}" \
    --reuse-in-ci \
    --no-write-history
  python3 -m status_page validate --out-dir site/dist
  touch site/dist/.nojekyll
}

main() {
  local subcmd=${1:-full}
  case "${subcmd}" in
    full) build_full ;;
    fast) build_fast ;;
    *)
      echo "usage: status-page.sh [full|fast]" >&2
      return 2
      ;;
  esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
