#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

collect_sections() {
  local history_dir=$1
  local failed=()

  if ! python3 -m status_page import-external \
    --section active_model \
    --url http://127.0.0.1:8080/api/snapshots/active_model \
    --history-dir "${history_dir}"; then
    failed+=("active_model")
  fi
  if ! python3 -m status_page import-external \
    --section pipeline_health \
    --url http://127.0.0.1:8080/api/snapshots/pipeline_health \
    --history-dir "${history_dir}"; then
    failed+=("pipeline_health")
  fi
  if ! python3 -m status_page collect-ops-harness \
    --history-dir "${history_dir}" \
    --repo "${GITHUB_REPOSITORY}"; then
    failed+=("ops_harness")
  fi

  if [[ ${#failed[@]} -gt 0 ]]; then
    echo "Failed to collect section(s): ${failed[*]}" >&2
    return 1
  fi
}

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local collect_status=0

  fetch_status_data "${history_dir}"
  collect_sections "${history_dir}" || collect_status=$?
  push_status_data "${history_dir}" "Update agents-vm status snapshots"
  return "${collect_status}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
