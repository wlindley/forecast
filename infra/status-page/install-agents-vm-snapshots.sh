#!/usr/bin/env bash
# Idempotent one-time owner installer for `.github/workflows/agents-vm-snapshots.yml`.
#
# Usage:
#   bash infra/status-page/install-agents-vm-snapshots.sh \
#     [--repo-dir <dir>] [--keep-legacy] [--dry-run]
#
# Why this script exists: `forecast-agent[bot]` intentionally lacks GitHub
# `workflows` permission and cannot modify `.github/workflows/`. Running this
# script once installs the consolidated `agents-vm` snapshot publisher workflow
# (covering `active_model`, `pipeline_health`, and `ops_harness`) and removes
# the superseded `active-model-snapshot.yml` workflow unless `--keep-legacy`.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${HERE}/../.." && pwd)
TEMPLATE="${HERE}/agents-vm-snapshots.yml"
KEEP_LEGACY=0
DRY_RUN=0

log() { printf '[status-page/install-agents-vm-snapshots] %s\n' "$*" >&2; }

usage() {
  cat >&2 <<'EOF'
usage: install-agents-vm-snapshots.sh [--repo-dir <dir>] [--keep-legacy] [--dry-run]
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --repo-dir)
        [[ $# -ge 2 ]] || { log "error: --repo-dir requires a value"; usage; exit 2; }
        REPO_DIR=$2; shift 2 ;;
      --keep-legacy) KEEP_LEGACY=1; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) log "error: unknown argument '$1'"; usage; exit 2 ;;
    esac
  done
}

validate_args() {
  if [[ ! -f ${TEMPLATE} ]]; then
    log "error: workflow template missing at ${TEMPLATE}"
    exit 2
  fi
  if [[ ! -d ${REPO_DIR} ]]; then
    log "error: repo directory does not exist: ${REPO_DIR}"
    exit 2
  fi
}

install_workflow() {
  local wf_dir="${REPO_DIR}/.github/workflows"
  local target="${wf_dir}/agents-vm-snapshots.yml"
  local legacy="${wf_dir}/active-model-snapshot.yml"
  local changed=0

  if [[ -f ${target} ]] && cmp -s "${TEMPLATE}" "${target}"; then
    log "up to date: ${target}"
  else
    if [[ ${DRY_RUN} -eq 1 ]]; then
      log "[dry-run] would install ${target} from ${TEMPLATE}"
    else
      mkdir -p "${wf_dir}"
      cp "${TEMPLATE}" "${target}"
      log "installed ${target}"
    fi
    changed=1
  fi

  if [[ ${KEEP_LEGACY} -eq 0 && -f ${legacy} ]]; then
    if [[ ${DRY_RUN} -eq 1 ]]; then
      log "[dry-run] would remove superseded workflow ${legacy}"
    else
      rm -f "${legacy}"
      log "removed superseded workflow ${legacy}"
    fi
    changed=1
  fi

  if [[ ${changed} -eq 1 && ${DRY_RUN} -eq 0 ]]; then
    log "next: commit and push .github/workflows/ changes to main:"
    log "  git add .github/workflows/agents-vm-snapshots.yml && git commit -m 'ci: consolidate agents-vm status snapshots workflow' && git push"
  fi
}

main() {
  parse_args "$@"
  validate_args
  install_workflow
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
