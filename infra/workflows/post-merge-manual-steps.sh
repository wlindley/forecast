#!/usr/bin/env bash
set -euo pipefail

main() {
  if [[ -z ${GITHUB_EVENT_PATH:-} || ! -f ${GITHUB_EVENT_PATH} ]]; then
    echo "post-merge manual-step: GITHUB_EVENT_PATH is required" >&2
    return 2
  fi
  if [[ -z ${GITHUB_REPOSITORY:-} ]]; then
    echo "post-merge manual-step: GITHUB_REPOSITORY is required" >&2
    return 2
  fi
  PYTHONPATH="tools${PYTHONPATH:+:${PYTHONPATH}}" \
    python3 -m issue_agent.post_merge_manual_step \
      --event-path "${GITHUB_EVENT_PATH}" \
      --repo "${GITHUB_REPOSITORY}" \
      --owner "${MANUAL_STEP_OWNER:-wlindley}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
