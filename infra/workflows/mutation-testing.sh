#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

install_dependencies() {
  python3 -m pip install --upgrade pip
  python3 -m pip install -r requirements.txt
  python3 -m pip install "cosmic-ray>=8.3,<9" "pytest>=8,<9"
}

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local budget="${TIME_BUDGET_MINUTES:-20}"
  local max_modules="${MAX_MODULES:-0}"

  install_dependencies
  fetch_status_data "${history_dir}"
  python3 -m mutation_testing run \
    --repo-dir . \
    --history-dir "${history_dir}" \
    --time-budget-minutes "${budget}" \
    --max-modules "${max_modules}" \
    --stale-days 14
  push_status_data "${history_dir}" "Update rotating mutation testing snapshot"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
