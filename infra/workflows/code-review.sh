#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

emit_code_review_status() {
  local run_json="$1"
  local status summary
  status=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1]).get("status", "ok"))' "${run_json}")
  summary=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1]).get("summary", ""))' "${run_json}")
  if [[ ${status} == "stale" ]]; then
    echo "::warning::Qualitative code review is stale: ${summary}"
    return 0
  fi
  if [[ ${status} == "error" ]]; then
    echo "::error::Qualitative code review failed: ${summary}"
    return 1
  fi
  return 0
}

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local max_units="${MAX_UNITS:-8}"
  local max_quota="${MAX_CLAUDE_QUOTA_PCT:-75}"
  local run_json

  add_local_bin_to_path
  fetch_status_data "${history_dir}"
  run_json=$(python3 -m code_review run \
    --repo-dir . \
    --history-dir "${history_dir}" \
    --max-units "${max_units}" \
    --max-claude-quota-pct "${max_quota}")
  printf '%s\n' "${run_json}"
  push_status_data "${history_dir}" "Update qualitative code_review snapshot"
  emit_code_review_status "${run_json}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
