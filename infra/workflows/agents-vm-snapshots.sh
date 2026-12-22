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

collect_primary_active_model() {
  local history_dir=$1 max_age=$2
  local timeout=${ACTIVE_MODEL_TIMEOUT_SECONDS:-30}
  python3 -m status_page import-external \
    --section active_model \
    --url http://127.0.0.1:8080/api/snapshots/active_model \
    --history-dir "${history_dir}" \
    --timeout "${timeout}" \
    --max-age-seconds "${max_age}"
}

collect_horizon_active_models() {
  local history_dir=$1 max_age=$2 slug sec
  local timeout=${ACTIVE_MODEL_TIMEOUT_SECONDS:-30}
  for slug in 1h 1w 1m; do
    sec="active_model_${slug}"
    if ! python3 -m status_page import-external \
      --section "${sec}" \
      --url "http://127.0.0.1:8080/api/snapshots/${sec}" \
      --history-dir "${history_dir}" \
      --timeout "${timeout}" \
      --max-age-seconds "${max_age}"; then
      echo "Warning: skipped optional horizon snapshot ${sec}" >&2
    fi
  done
}

collect_pipeline_health() {
  local history_dir=$1
  local timeout=${PIPELINE_HEALTH_TIMEOUT_SECONDS:-90}
  local max_attempts=${PIPELINE_HEALTH_MAX_ATTEMPTS:-2}
  local retry_delay=${PIPELINE_HEALTH_RETRY_DELAY_SECONDS:-5}
  local attempt=1
  while (( attempt <= max_attempts )); do
    if python3 -m status_page import-external \
      --section pipeline_health \
      --url http://127.0.0.1:8080/api/snapshots/pipeline_health \
      --history-dir "${history_dir}" \
      --timeout "${timeout}"; then
      return 0
    fi
    if (( attempt < max_attempts )); then
      echo "Retrying pipeline_health collection (${attempt}/${max_attempts})..." >&2
      sleep "${retry_delay}"
    fi
    attempt=$((attempt + 1))
  done
  return 1
}

collect_data_granularity() {
  local history_dir=$1
  local timeout=${DATA_GRANULARITY_TIMEOUT_SECONDS:-240}
  local max_bytes=${DATA_GRANULARITY_MAX_BYTES:-4194304}
  python3 -m status_page import-external \
    --section data_granularity \
    --url http://127.0.0.1:8080/api/snapshots/data_granularity \
    --history-dir "${history_dir}" \
    --timeout "${timeout}" \
    --max-bytes "${max_bytes}"
}

collect_sections() {
  local history_dir=$1
  local active_dir=${2:-$1}
  local max_age=${ACTIVE_MODEL_MAX_AGE_SECONDS:-3600}
  local failed=()

  check_db_readiness || failed+=("db_readiness")
  collect_primary_active_model "${active_dir}" "${max_age}" || failed+=("active_model")
  collect_horizon_active_models "${active_dir}" "${max_age}"
  if ! collect_pipeline_health "${history_dir}"; then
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
  local active_dir=$1
  local max_age=${ACTIVE_MODEL_MAX_AGE_SECONDS:-3600}

  collect_primary_active_model "${active_dir}" "${max_age}"
  collect_horizon_active_models "${active_dir}" "${max_age}"
}

sync_active_history_and_clean() {
  local active_dir=$1 history_dir=$2
  if [[ -d ${active_dir}/snapshots ]]; then
    python3 -m status_page merge-history --src "${active_dir}" --dst "${history_dir}" --history-only >/dev/null
    find "${active_dir}/snapshots" -name "history.jsonl" -delete
  fi
}

main() {
  local subcmd=${1:-all}
  local history_dir="${RUNNER_TEMP}/status-data"
  local active_dir="${RUNNER_TEMP}/status-active"
  local collect_status=0

  case "${subcmd}" in
    all)
      fetch_status_data "${history_dir}"
      rm -rf "${active_dir}" && mkdir -p "${active_dir}"
      collect_sections "${history_dir}" "${active_dir}" || collect_status=$?
      sync_active_history_and_clean "${active_dir}" "${history_dir}"
      push_status_active "${active_dir}" "Update active_model status snapshot"
      push_status_data "${history_dir}" "Update agents-vm status snapshots"
      return "${collect_status}"
      ;;
    active_model)
      fetch_status_data "${history_dir}"
      rm -rf "${active_dir}" && mkdir -p "${active_dir}"
      collect_active_model "${active_dir}"
      sync_active_history_and_clean "${active_dir}" "${history_dir}"
      push_status_active "${active_dir}" "Update active_model status snapshot"
      push_status_data "${history_dir}" "Update active_model status history"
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
