#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/issue-agent.yml`.
#
# User docs:
#   Configures local bot git identity/credentials, exposes `agy` on PATH, and
#   dispatches pending owner issues/PRs via `issue_agent.dispatch`.
#
# Maintainer docs:
#   Runs on the self-hosted `forecast-agent` runner. Writes authenticate using
#   the GitHub App token minted by `issue_agent.dispatch`, never `GITHUB_TOKEN`.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

configure_bot_git() {
  git config --local user.name "forecast-agent[bot]"
  git config --local user.email "6053044+forecast-agent[bot]@users.noreply.github.com"
  git config --local credential.https://github.com.helper '!gh auth git-credential'
}

main() {
  add_local_bin_to_path
  configure_bot_git
  agy --version || echo "agy --version unsupported"
  PYTHONPATH="tools${PYTHONPATH:+:${PYTHONPATH}}" \
    python3 -m issue_agent.dispatch \
      --repo wlindley/forecast \
      --owner wlindley \
      --agent-login "forecast-agent[bot]" \
      --app-config tools/issue_agent/app.json
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
