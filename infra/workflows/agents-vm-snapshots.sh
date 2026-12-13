#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/agents-vm-snapshots.yml`.
#
# User docs:
#   Seeds `status-data`, collects `active_model`, `pipeline_health` (via
#   loopback HTTP `127.0.0.1:8080`), and `ops_harness` snapshots, pushes any
#   succeeded sections to `status-data`, then exits non-zero if any section
#   failed to collect.
#
# Maintainer docs:
#   Runs on `main` only on the self-hosted `forecast-agent` runner. Partial
#   successes are still pushed before failing so one degraded endpoint does not
#   block fresh snapshots for healthy sections.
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
    printf '%s\n' "${failed[*]}"
  fi
}

main() {
  local history_dir="${RUNNER_TEMP}/status-data"
  local failed_sections

  fetch_status_data "${history_dir}"
  failed_sections="$(collect_sections "${history_dir}")"
  push_status_data "${history_dir}" "Update agents-vm status snapshots"

  if [[ -n ${failed_sections} ]]; then
    echo "Failed to collect section(s): ${failed_sections}" >&2
    return 1
  fi
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
