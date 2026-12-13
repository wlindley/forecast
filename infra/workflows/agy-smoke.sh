#!/usr/bin/env bash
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
