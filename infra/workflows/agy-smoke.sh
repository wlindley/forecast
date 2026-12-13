#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/agy-smoke.yml`.
#
# User docs:
#   Exposes `agy` on PATH, prints its version if supported, and verifies every
#   configured model in `tools/issue_agent/models.json` works headless.
#
# Maintainer docs:
#   Runs on the self-hosted `forecast-agent` runner via manual dispatch.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

main() {
  add_local_bin_to_path
  agy --version || echo "agy --version unsupported"
  PYTHONPATH="tools${PYTHONPATH:+:${PYTHONPATH}}" python3 -m issue_agent.smoke
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
