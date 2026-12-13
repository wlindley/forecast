#!/usr/bin/env bash

log() { printf '[forecast-data] %s\n' "$*" >&2; }

require_root() {
  if [[ ${EUID} -ne 0 ]]; then
    log "error: must be run as root (use sudo)"
    return 1
  fi
}

normalize_bucket_uri() {
  local uri=$1
  while [[ ${uri} == */ ]]; do
    uri=${uri%/}
  done
  printf '%s\n' "${uri}"
}

valid_bucket_uri() {
  local raw=$1
  if [[ ${raw} != gs://* || ${raw} =~ [[:space:]] ]]; then
    return 1
  fi
  local rest=${raw#gs://}
  while [[ ${rest} == */ ]]; do
    rest=${rest%/}
  done
  [[ -n ${rest} ]] || return 1
  local bucket=${rest%%/*}
  if [[ ! ${bucket} =~ ^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$ ]]; then
    return 1
  fi
  if [[ ${rest} == */* ]]; then
    local prefix=${rest#*/} seg
    local -a segs
    IFS='/' read -r -a segs <<<"${prefix}"
    for seg in "${segs[@]}"; do
      if [[ -z ${seg} || ${seg} == "." || ${seg} == ".." ]]; then
        return 1
      fi
    done
  fi
  return 0
}

render_config_env() {
  local bucket_uri
  bucket_uri=$(normalize_bucket_uri "$1")
  local data_dir=${2:-/var/lib/forecast-data}
  cat <<EOF
FORECAST_DATA_DIR=${data_dir}
FORECAST_BACKUP_BUCKET=${bucket_uri}
HOME=${data_dir}
CLOUDSDK_CONFIG=${data_dir}/.gcloud
PYTHONPATH=/opt/forecast-data/current
PATH=/opt/forecast-data/current/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/google-cloud-cli/current/bin:/snap/google-cloud-sdk/current/bin:/snap/bin
EOF
}
