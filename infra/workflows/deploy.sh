#!/usr/bin/env bash
set -euo pipefail

main() {
  local sha
  sha="$(git rev-parse HEAD)"
  PYTHONPATH="/usr/local/lib/forecast-deploy" \
    /usr/bin/python3 -m forecast_deploy.cli deploy \
      --source "${GITHUB_WORKSPACE:-$(pwd)}" \
      --sha "${sha}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
