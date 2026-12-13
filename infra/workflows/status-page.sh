#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/status-page.yml`.
#
# User docs:
#   Installs Python and site dependencies, builds the static SPA, computes its
#   content-hashed `appVersion`, seeds `status-data` history, builds and
#   validates the `status_page` data bundle, persists updated history to
#   `status-data`, and writes `site/dist/.nojekyll` for GitHub Pages upload.
#
# Maintainer docs:
#   Runs exclusively on GitHub-hosted `ubuntu-latest`. Requires `TRIGGER_NAME`
#   and `GIT_SHA` (supplied by the workflow from GitHub context).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

compute_app_version() {
  local dist_dir=${1:-site/dist}
  # Why content-hash `site/dist` excluding `data/*`: nightly and backend-only
  # updates keep `appVersion` stable so open tabs hot-swap JSON without reloading.
  find "${dist_dir}" -type f ! -path "${dist_dir}/data/*" -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 sha256sum \
    | sha256sum \
    | cut -c1-16
}

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local trigger_name="${TRIGGER_NAME:-workflow_dispatch}"
  local git_sha="${GIT_SHA:-$(git rev-parse HEAD)}"
  local app_version

  pip install -r requirements.txt
  npm --prefix site ci --no-audit --no-fund
  npm --prefix site run build
  app_version="$(compute_app_version site/dist)"

  fetch_status_data "${history_dir}"
  python3 -m status_page build \
    --repo-dir . \
    --out-dir site/dist \
    --history-dir "${history_dir}" \
    --trigger "${trigger_name}" \
    --app-version "${app_version}"
  python3 -m status_page validate --out-dir site/dist
  push_status_data "${history_dir}" "Update status-page history (${trigger_name}: ${git_sha})"
  touch site/dist/.nojekyll
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
