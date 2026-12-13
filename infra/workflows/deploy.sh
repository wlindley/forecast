#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/deploy.yml`.
#
# User docs:
#   Resolves the checked-out commit SHA and invokes the installed
#   `forecast_deploy.cli` release deployer with health check and rollback.
#
# Maintainer docs:
#   Runs on the dedicated non-sudo `forecast-deploy` runner. Uses the host's
#   `/usr/bin/python3` and `/usr/local/lib/forecast-deploy` so deployment
#   orchestration stays pinned to the trusted host installation.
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
