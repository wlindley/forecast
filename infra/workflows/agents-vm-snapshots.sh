#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

check_db_readiness() {
  local timeout=${DB_READINESS_TIMEOUT_SECONDS:-60}
  local body
  if ! body=$(curl -fsS --max-time "${timeout}" http://127.0.0.1:8080/api/health?mode=ready 2>&1); then
    echo "DB readiness check failed: ${body}" >&2
    return 1
  fi
}

collect_horizon_active_models() {
  local history_dir=$1 max_age=$2 slug sec
  for slug in 1h 1w 1m; do
    sec="active_model_${slug}"
    if ! python3 -m status_page import-external \
      --section "${sec}" \
      --url "http://127.0.0.1:8080/api/snapshots/${sec}" \
      --history-dir "${history_dir}" \
      --max-age-seconds "${max_age}"; then
      echo "Warning: skipped optional horizon snapshot ${sec}" >&2
    fi
  done
}

collect_data_granularity() {
  local history_dir=$1
  local timeout=${DATA_GRANULARITY_TIMEOUT_SECONDS:-180}
  python3 -m status_page import-external \
    --section data_granularity \
    --url http://127.0.0.1:8080/api/snapshots/data_granularity \
    --history-dir "${history_dir}" \
    --timeout "${timeout}"
}

collect_sections() {
  local history_dir=$1
  local max_age=${ACTIVE_MODEL_MAX_AGE_SECONDS:-3600}
  local health_timeout=${PIPELINE_HEALTH_TIMEOUT_SECONDS:-60}
  local failed=()

  check_db_readiness || failed+=("db_readiness")
  if ! python3 -m status_page import-external \
    --section active_model \
    --url http://127.0.0.1:8080/api/snapshots/active_model \
    --history-dir "${history_dir}" \
    --max-age-seconds "${max_age}"; then
    failed+=("active_model")
  fi
  collect_horizon_active_models "${history_dir}" "${max_age}"
  if ! python3 -m status_page import-external \
    --section pipeline_health \
    --url http://127.0.0.1:8080/api/snapshots/pipeline_health \
    --history-dir "${history_dir}" \
    --timeout "${health_timeout}"; then
    failed+=("pipeline_health")
  fi
  collect_data_granularity "${history_dir}" || failed+=("data_granularity")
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

collect_active_model() {
  local history_dir=$1
  local max_age=${ACTIVE_MODEL_MAX_AGE_SECONDS:-3600}

  python3 -m status_page import-external \
    --section active_model \
    --url http://127.0.0.1:8080/api/snapshots/active_model \
    --history-dir "${history_dir}" \
    --max-age-seconds "${max_age}"
  collect_horizon_active_models "${history_dir}" "${max_age}"
}

main() {
  local subcmd=${1:-all}
  local history_dir="${RUNNER_TEMP}/status-data"
  local collect_status=0

  case "${subcmd}" in
    all)
      fetch_status_data "${history_dir}"
      collect_sections "${history_dir}" || collect_status=$?
      push_status_data "${history_dir}" "Update agents-vm status snapshots"
      return "${collect_status}"
      ;;
    active_model)
      fetch_status_data "${history_dir}"
      collect_active_model "${history_dir}"
      push_status_data "${history_dir}" "Update active_model status snapshot"
      ;;
    *)
      echo "usage: agents-vm-snapshots.sh [all|active_model]" >&2
      return 2
      ;;
  esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
