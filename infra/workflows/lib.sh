#!/usr/bin/env bash
# Shared helper library for GitHub Actions workflow scripts under `infra/workflows/`.
#
# User docs:
#   Source this file from an `infra/workflows/<name>.sh` entrypoint:
#     SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
#     # shellcheck source=lib.sh
#     source "${SCRIPT_DIR}/lib.sh"
#
# Maintainer docs:
#   Provides DRY helpers for common workflow operations: adding `~/.local/bin`
#   to PATH (where `agy` is installed on `agents-vm`), seeding `status-data`
#   history or a single snapshot file from the orphan branch, and pushing
#   updated history via `infra/status-page/push_history.sh`.

add_local_bin_to_path() {
  # `add-agent.sh` installs `agy` per user into `~/.local/bin`, which the
  # systemd runner service's default PATH omits.
  export PATH="${HOME}/.local/bin:${PATH}"
}

fetch_status_data() {
  local dest_dir=$1
  local repo_dir=${2:-.}
  local remote=${3:-origin}
  local branch=${4:-status-data}

  rm -rf "${dest_dir}"
  mkdir -p "${dest_dir}"
  if git -C "${repo_dir}" ls-remote --exit-code --heads "${remote}" "${branch}" >/dev/null 2>&1; then
    git -C "${repo_dir}" fetch --depth 1 "${remote}" "refs/heads/${branch}"
    git -C "${repo_dir}" archive FETCH_HEAD | tar -x -C "${dest_dir}"
  fi
}

fetch_status_data_file() {
  local branch_path=$1
  local dest_file=$2
  local repo_dir=${3:-.}
  local remote=${4:-origin}
  local branch=${5:-status-data}

  rm -f "${dest_file}"
  if git -C "${repo_dir}" ls-remote --exit-code --heads "${remote}" "${branch}" >/dev/null 2>&1; then
    git -C "${repo_dir}" fetch --depth 1 "${remote}" "refs/heads/${branch}"
    git -C "${repo_dir}" show "FETCH_HEAD:${branch_path}" > "${dest_file}" 2>/dev/null || rm -f "${dest_file}"
  fi
}

push_status_data() {
  local history_dir=$1
  local message=$2
  local repo_dir=${3:-.}
  local branch=${4:-status-data}
  local remote=${5:-origin}

  bash infra/status-page/push_history.sh \
    --repo-dir "${repo_dir}" \
    --history-dir "${history_dir}" \
    --branch "${branch}" \
    --remote "${remote}" \
    --message "${message}"
}
