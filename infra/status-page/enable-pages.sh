#!/usr/bin/env bash
# Idempotent one-command owner setup for the GitHub Pages status site.
#
# Usage:
#   bash infra/status-page/enable-pages.sh \
#     [--repo wlindley/forecast] [--repo-dir <dir>] [--dry-run]
#
# Why this script exists: `forecast-agent` intentionally does not hold
# repo-admin `pages: write` permissions. Running this script once verifies
# `.github/workflows/status-page.yml` is present and configures GitHub Pages
# (`build_type=workflow`).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd "${HERE}/../.." && pwd)
REPO="wlindley/forecast"
DRY_RUN=0

log() { printf '[status-page/enable-pages] %s\n' "$*" >&2; }

usage() {
  cat >&2 <<'EOF'
usage: enable-pages.sh [--repo <owner/name>] [--repo-dir <dir>] [--dry-run]
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --repo) REPO=${2:-}; shift 2 ;;
      --repo-dir) REPO_DIR=${2:-}; shift 2 ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) log "error: unknown argument '$1'"; usage; exit 2 ;;
    esac
  done
}

validate_args() {
  if [[ ! ${REPO} =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
    log "error: --repo must be in 'owner/name' format (got '${REPO}')"
    exit 2
  fi
  local workflow="${REPO_DIR}/.github/workflows/status-page.yml"
  if [[ ! -f ${workflow} ]]; then
    log "error: workflow missing at ${workflow}"
    exit 2
  fi
}

check_prerequisites() {
  command -v gh >/dev/null 2>&1 || { log "error: 'gh' CLI is required"; exit 1; }
  gh auth status >/dev/null 2>&1 || { log "error: run 'gh auth login' first"; exit 1; }
}

ensure_pages_workflow_source() {
  local output status=0
  output=$(gh api "repos/${REPO}/pages" --jq '.build_type' 2>&1) || status=$?
  if [[ ${status} -eq 0 ]]; then
    if [[ ${output} == "workflow" ]]; then
      log "GitHub Pages already configured for GitHub Actions (${REPO})"
      return 0
    fi
    if [[ ${DRY_RUN} -eq 1 ]]; then
      log "[dry-run] would switch GitHub Pages build_type from '${output}' to 'workflow'"
      return 0
    fi
    gh api --method PUT "repos/${REPO}/pages" -f build_type=workflow >/dev/null
    log "switched GitHub Pages build_type from '${output}' to 'workflow'"
    return 0
  fi
  if [[ ${output} != *404* ]]; then
    log "error: failed querying GitHub Pages settings: ${output}"
    return 1
  fi
  if [[ ${DRY_RUN} -eq 1 ]]; then
    log "[dry-run] would enable GitHub Pages (build_type=workflow) on ${REPO}"
    return 0
  fi
  gh api --method POST "repos/${REPO}/pages" -f build_type=workflow >/dev/null
  log "enabled GitHub Pages (build_type=workflow) on ${REPO}"
}

main() {
  parse_args "$@"
  validate_args
  check_prerequisites
  ensure_pages_workflow_source
  local owner="${REPO%%/*}" name="${REPO#*/}"
  log "done. Status page URL: https://${owner}.github.io/${name}/"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
