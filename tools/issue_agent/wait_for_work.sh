#!/usr/bin/env bash
# Block (without any LLM involvement) until at least one owner thread awaits
# an agent reply, then print the pending JSON and exit 0. The poller subagent
# runs this in the background and is woken only when it exits, so idle polling
# costs zero tokens. Transient gh/network errors are logged and retried.
set -u
INTERVAL="${POLL_INTERVAL_SECONDS:-300}"
cd "$(dirname "$0")/../.."
while true; do
  if out="$(PYTHONPATH=tools python3 -m issue_agent.github_source 2>&1)"; then
    if [ "$out" != "[]" ]; then echo "$out"; exit 0; fi
  else
    echo "$(date -Is) poll failed: $out" >&2
  fi
  sleep "$INTERVAL"
done
