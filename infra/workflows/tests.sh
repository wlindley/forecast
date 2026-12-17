#!/usr/bin/env bash
set -euo pipefail

req_sha256() {
  local req_file=$1
  sha256sum "${req_file}" | awk '{print $1}'
}

venv_is_ready() {
  local venv_dir=$1
  local expected_sha=$2
  local stamp="${venv_dir}/.forecast-req-sha256"
  [[ -x "${venv_dir}/bin/python" && -f "${stamp}" ]] || return 1
  [[ "$(cat "${stamp}")" == "${expected_sha}" ]] || return 1
  "${venv_dir}/bin/python" -c "import sys" >/dev/null 2>&1
}

install_requirements() {
  local venv_dir=$1
  local req_file=$2
  rm -rf "${venv_dir}"
  mkdir -p "$(dirname "${venv_dir}")"
  if command -v uv >/dev/null 2>&1; then
    uv venv "${venv_dir}" --python "$(command -v python3)"
    uv pip install --python "${venv_dir}/bin/python" --index-strategy unsafe-best-match -r "${req_file}"
  else
    python3 -m venv "${venv_dir}"
    "${venv_dir}/bin/pip" install -r "${req_file}"
  fi
}

ensure_venv() {
  local venv_dir=$1
  local req_file=$2
  local expected_sha
  expected_sha="$(req_sha256 "${req_file}")"
  if venv_is_ready "${venv_dir}" "${expected_sha}"; then
    echo "Reusing cached virtualenv: ${venv_dir}"
    return 0
  fi
  install_requirements "${venv_dir}" "${req_file}"
  printf '%s\n' "${expected_sha}" > "${venv_dir}/.forecast-req-sha256"
}

main() {
  local venv_dir="${TEST_VENV_DIR:-${HOME}/.cache/forecast-venv}"
  local mypy_cache_dir="${MYPY_CACHE_DIR:-${HOME}/.cache/forecast-mypy}"
  local jobs="${TEST_JOBS:-4}"
  ensure_venv "${venv_dir}" requirements.txt
  mkdir -p "${mypy_cache_dir}"
  export PATH="${venv_dir}/bin:${PATH}"
  "${venv_dir}/bin/python" tools/run_tests.py \
    --jobs "${jobs}" \
    --consolidated-mypy \
    --mypy-cache-dir "${mypy_cache_dir}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
