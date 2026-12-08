#!/usr/bin/env bash
# Persist status-page history snapshots to an orphan git branch with retry.
#
# Usage:
#   bash infra/status-page/push_history.sh --history-dir <dir> \
#     [--repo-dir .] [--branch status-data] [--remote origin] \
#     [--max-retries 4] [--retry-delay 1] [--message <msg>]
#
# Why `git worktree`: attaching a temporary worktree to `--repo-dir` inherits
# `actions/checkout@v4`'s `.git/config` auth headers without modifying the
# checked-out `main` tree or leaking credentials into separate clones.
set -euo pipefail

REPO_DIR="."
HISTORY_DIR=""
BRANCH="status-data"
REMOTE="origin"
MAX_RETRIES=4
RETRY_DELAY=1
COMMIT_MESSAGE="Update status-page history"
AUTHOR_NAME="github-actions[bot]"
AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"

WORKTREE_DIR=""
TMP_ORPHAN_BRANCH=""

log() { printf '[status-page/push-history] %s\n' "$*" >&2; }

usage() {
  cat >&2 <<'EOF'
usage: push_history.sh --history-dir <dir> [--repo-dir <dir>] [--branch <name>]
                       [--remote <name>] [--max-retries <n>] [--retry-delay <sec>]
                       [--message <msg>] [--author-name <name>] [--author-email <email>]
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --repo-dir) REPO_DIR=${2:-}; shift 2 ;;
      --history-dir) HISTORY_DIR=${2:-}; shift 2 ;;
      --branch) BRANCH=${2:-}; shift 2 ;;
      --remote) REMOTE=${2:-}; shift 2 ;;
      --max-retries) MAX_RETRIES=${2:-}; shift 2 ;;
      --retry-delay) RETRY_DELAY=${2:-}; shift 2 ;;
      --message) COMMIT_MESSAGE=${2:-}; shift 2 ;;
      --author-name) AUTHOR_NAME=${2:-}; shift 2 ;;
      --author-email) AUTHOR_EMAIL=${2:-}; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) log "error: unknown argument '$1'"; usage; exit 2 ;;
    esac
  done
}

validate_args() {
  if [[ -z ${HISTORY_DIR} || ! -d ${HISTORY_DIR} ]]; then
    log "error: --history-dir must point to an existing directory"
    usage
    exit 2
  fi
  if [[ ! -d ${REPO_DIR} ]] || ! git -C "${REPO_DIR}" rev-parse --git-dir >/dev/null 2>&1; then
    log "error: --repo-dir '${REPO_DIR}' is not a git repository"
    exit 2
  fi
  if [[ ! ${MAX_RETRIES} =~ ^[1-9][0-9]*$ ]]; then
    log "error: --max-retries must be a positive integer"
    exit 2
  fi
  if [[ ! ${RETRY_DELAY} =~ ^[0-9]+$ ]]; then
    log "error: --retry-delay must be a non-negative integer"
    exit 2
  fi
}

cleanup_worktree() {
  if [[ -n ${WORKTREE_DIR} ]]; then
    git -C "${REPO_DIR}" worktree remove --force "${WORKTREE_DIR}" >/dev/null 2>&1 || true
    rm -rf "${WORKTREE_DIR}"
    WORKTREE_DIR=""
  fi
  if [[ -n ${TMP_ORPHAN_BRANCH} ]]; then
    git -C "${REPO_DIR}" branch -D "${TMP_ORPHAN_BRANCH}" >/dev/null 2>&1 || true
    TMP_ORPHAN_BRANCH=""
  fi
}

prepare_worktree() {
  WORKTREE_DIR=$(mktemp -d)
  if git -C "${REPO_DIR}" ls-remote --exit-code --heads "${REMOTE}" "${BRANCH}" >/dev/null 2>&1; then
    git -C "${REPO_DIR}" fetch --depth 1 "${REMOTE}" "refs/heads/${BRANCH}" >/dev/null 2>&1
    git -C "${REPO_DIR}" worktree add --detach "${WORKTREE_DIR}" FETCH_HEAD >/dev/null 2>&1
    return 0
  fi
  # Bootstrap a true orphan branch with zero shared commit ancestry with `main`.
  TMP_ORPHAN_BRANCH="__status_orphan_${$}_${RANDOM}"
  git -C "${REPO_DIR}" worktree add --detach "${WORKTREE_DIR}" HEAD >/dev/null 2>&1
  git -C "${WORKTREE_DIR}" checkout --orphan "${TMP_ORPHAN_BRANCH}" >/dev/null 2>&1
  git -C "${WORKTREE_DIR}" rm -rf --ignore-unmatch . >/dev/null 2>&1
}

sync_history_dir() {
  # Why Python merge: concurrent writers on `status-data` may touch different
  # sections or append distinct `pointId` rows to the same `history.jsonl`.
  python3 - "${HISTORY_DIR}" "${WORKTREE_DIR}" <<'PY'
import json, shutil, sys
from pathlib import Path

src_root, dst_root = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()

def load_jsonl(path: Path) -> dict[str, dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    objs = (json.loads(line) for line in lines if line.strip())
    return {str(obj["pointId"]): obj for obj in objs}

for src in sorted(p for p in src_root.rglob("*") if p.is_file() and ".git" not in p.relative_to(src_root).parts):
    dst = dst_root / src.relative_to(src_root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.name == "history.jsonl" and dst.is_file():
        merged = {**load_jsonl(dst), **load_jsonl(src)}
        ordered = sorted(merged.values(), key=lambda p: (str(p.get("timestamp", "")), str(p["pointId"])))
        dst.write_text("".join(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")
    else:
        shutil.copy2(src, dst)
PY
}

commit_and_push() {
  git -C "${WORKTREE_DIR}" add -A
  if git -C "${WORKTREE_DIR}" diff --cached --quiet; then
    log "no history changes to push"
    return 0
  fi
  git -C "${WORKTREE_DIR}" \
    -c "user.name=${AUTHOR_NAME}" \
    -c "user.email=${AUTHOR_EMAIL}" \
    commit -m "${COMMIT_MESSAGE}" >/dev/null
  git -C "${WORKTREE_DIR}" push "${REMOTE}" "HEAD:refs/heads/${BRANCH}" >/dev/null 2>&1
}

main() {
  parse_args "$@"
  validate_args
  trap cleanup_worktree EXIT

  local attempt=1
  while [[ ${attempt} -le ${MAX_RETRIES} ]]; do
    cleanup_worktree
    prepare_worktree
    sync_history_dir
    if commit_and_push; then
      cleanup_worktree
      return 0
    fi
    log "push attempt ${attempt}/${MAX_RETRIES} rejected; retrying after refresh"
    cleanup_worktree
    if [[ ${attempt} -lt ${MAX_RETRIES} && ${RETRY_DELAY} -gt 0 ]]; then
      sleep "${RETRY_DELAY}"
    fi
    attempt=$((attempt + 1))
  done

  log "error: push to ${REMOTE}/${BRANCH} failed after ${MAX_RETRIES} attempt(s)"
  return 1
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
