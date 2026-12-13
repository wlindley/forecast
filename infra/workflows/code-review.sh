#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local max_units="${MAX_UNITS:-8}"
  local max_quota="${MAX_CLAUDE_QUOTA_PCT:-75}"

  add_local_bin_to_path
  fetch_status_data "${history_dir}"
  python3 -m code_review run \
    --repo-dir . \
    --history-dir "${history_dir}" \
    --max-units "${max_units}" \
    --max-claude-quota-pct "${max_quota}"
  push_status_data "${history_dir}" "Update qualitative code_review snapshot"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
