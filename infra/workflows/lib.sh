#!/usr/bin/env bash

add_local_bin_to_path() {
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

push_status_active() {
  local active_dir=$1
  local message=$2
  local repo_dir=${3:-.}
  local branch=${4:-status-active}
  local remote=${5:-origin}

  bash infra/status-page/push_history.sh \
    --repo-dir "${repo_dir}" \
    --history-dir "${active_dir}" \
    --branch "${branch}" \
    --remote "${remote}" \
    --message "${message}" \
    --force-orphan
}

overlay_status_active() {
  local dest_dir=$1
  local repo_dir=${2:-.}
  local remote=${3:-origin}
  local branch=${4:-status-active}
  local tmp_dir="${dest_dir}.active"

  fetch_status_data "${tmp_dir}" "${repo_dir}" "${remote}" "${branch}"
  if [[ -n $(find "${tmp_dir}" -mindepth 1 -print -quit 2>/dev/null) ]]; then
    python3 -m status_page merge-history --src "${tmp_dir}" --dst "${dest_dir}" >/dev/null
  fi
  rm -rf "${tmp_dir}"
}
