#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# shellcheck source=agents-vm/lib.sh
source "${HERE}/agents-vm/lib.sh"

valid_bucket_uri() {
  [[ $1 =~ ^gs://[a-z0-9][a-z0-9._-]{1,61}[a-z0-9](/[A-Za-z0-9._-]+)*$ ]]
}

parse_args() {
  if [[ $# -lt 1 || $# -gt 2 ]]; then
    log "usage: setup-vm.sh gs://<bucket>[/prefix] [agent-name]"
    exit 2
  fi
  if ! valid_bucket_uri "$1"; then
    log "error: invalid GCS bucket URI '$1' (expected gs://<bucket>[/prefix])"
    exit 2
  fi
  local agent=${2:-forecast-agent}
  if ! valid_agent_name "${agent}"; then
    log "error: invalid agent name '${agent}' (lowercase letter, then [a-z0-9-], max 32)"
    exit 2
  fi
}

main() {
  parse_args "$@"
  require_root || exit 1
  local bucket=$1
  local agent=${2:-forecast-agent}

  bash "${HERE}/agents-vm/bootstrap.sh"
  bash "${HERE}/agents-vm/add-agent.sh" "${agent}"
  bash "${HERE}/forecast-data/setup.sh" "${bucket}"
  bash "${HERE}/deploy/setup.sh"
  bash "${HERE}/forecast-backtest/setup.sh" "${bucket}"

  log "done. See infra/VM_SETUP.md for one-time sign-in, secrets, and runner registration."
}

main "$@"
