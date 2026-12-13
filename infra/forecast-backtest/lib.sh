#!/usr/bin/env bash
# Shared pure helpers for infra/forecast-backtest/setup.sh. Source it; don't execute it.
#
# Consumer: `source lib.sh`, then call the helpers below. All are side-effect free
# (print or return a status) except `log`, which writes to stderr.
# Maintainer: keep these pure so tests/test_lib.py can exercise them without root.

log() { printf '[forecast-backtest] %s\n' "$*" >&2; }

# Fails (status 1) unless the effective user is root.
require_root() {
  [[ ${EUID} -eq 0 ]] && return 0
  log "error: must be run as root (use sudo)"
  return 1
}

# Normalize a gs:// URI by stripping trailing slashes.
normalize_bucket_uri() {
  local uri=$1
  while [[ ${uri} == */ ]]; do uri=${uri%/}; done
  printf '%s\n' "${uri}"
}

# Validate `gs://<bucket>[/prefix]` using GCS bucket naming rules and safe path segments.
valid_bucket_uri() {
  local raw=$1
  [[ ${raw} == gs://* && ! ${raw} =~ [[:space:]] ]] || return 1
  local rest=${raw#gs://}
  while [[ ${rest} == */ ]]; do rest=${rest%/}; done
  [[ -n ${rest} ]] || return 1
  local bucket=${rest%%/*}
  [[ ${bucket} =~ ^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$ ]] || return 1
  if [[ ${rest} == */* ]]; then
    local prefix=${rest#*/} seg
    local -a segs
    IFS='/' read -r -a segs <<<"${prefix}"
    for seg in "${segs[@]}"; do
      [[ -n ${seg} && ${seg} != "." && ${seg} != ".." && ${seg} =~ ^[A-Za-z0-9._-]+$ ]] || return 1
    done
  fi
  return 0
}

# Derive the backtest artifacts prefix (`gs://<bucket>[/prefix]/backtest-artifacts`) idempotently.
artifact_bucket_uri() {
  local uri
  uri=$(normalize_bucket_uri "$1")
  if [[ ${uri} == */backtest-artifacts ]]; then
    printf '%s\n' "${uri}"
  else
    printf '%s/backtest-artifacts\n' "${uri}"
  fi
}

# Validate an absolute path for the runner directory (no traversal, trailing slash, or metachars).
valid_runner_dir() {
  local dir=$1
  [[ -n ${dir} && ${dir} == /* && ${dir} != "/" && ${dir} != */ ]] || return 1
  [[ ${dir} =~ ^/[A-Za-z0-9._/-]+$ && ${dir} != *"//"* ]] || return 1
  local seg
  local -a segs
  IFS='/' read -r -a segs <<<"${dir#/}"
  for seg in "${segs[@]}"; do
    [[ -n ${seg} && ${seg} != "." && ${seg} != ".." ]] || return 1
  done
  return 0
}

# Validate cgroup v2 resource limits sized safely for e2-medium (2 vCPU, 3.8 GiB RAM).
# Args: cpu_weight cpu_quota mem_high mem_max mem_swap_max io_weight
valid_resource_limits() {
  [[ $# -eq 6 ]] || return 1
  local cpu_weight=$1 cpu_quota=$2 mem_high=$3 mem_max=$4 mem_swap=$5 io_weight=$6
  [[ ${cpu_weight} =~ ^[1-9][0-9]*$ ]] || return 1
  (( cpu_weight >= 1 && cpu_weight <= 10000 )) || return 1
  [[ ${io_weight} =~ ^[1-9][0-9]*$ ]] || return 1
  (( io_weight >= 1 && io_weight <= 10000 )) || return 1
  [[ ${cpu_quota} =~ ^[1-9][0-9]*%$ ]] || return 1
  local quota_pct=${cpu_quota%\%}
  (( quota_pct >= 1 && quota_pct <= 100 )) || return 1
  [[ ${mem_high} =~ ^[1-9][0-9]*M$ && ${mem_max} =~ ^[1-9][0-9]*M$ ]] || return 1
  [[ ${mem_swap} =~ ^(0|[1-9][0-9]*)M$ ]] || return 1
  local high_m=${mem_high%M} max_m=${mem_max%M} swap_m=${mem_swap%M}
  # Why: MemoryHigh must fire below MemoryMax so kernel reclaim throttles before OOM,
  # and MemoryMax <= 2048M preserves headroom for forecast-data and forecast-agent.
  (( high_m >= 128 && max_m > high_m && max_m <= 2048 && swap_m <= 1024 )) || return 1
  return 0
}

# Validate a systemd .slice file has accounting enabled and safe e2-medium resource limits.
validate_slice_file() {
  local slice_path=$1
  if [[ ! -f ${slice_path} ]]; then
    log "error: slice file not found: ${slice_path}"
    return 1
  fi
  local cpu_acc="" mem_acc="" io_acc=""
  local cpu_weight="" cpu_quota="" mem_high="" mem_max="" mem_swap="" io_weight="" key val
  while IFS='=' read -r key val || [[ -n ${key} ]]; do
    case "${key}" in
      CPUAccounting) cpu_acc=${val} ;;
      MemoryAccounting) mem_acc=${val} ;;
      IOAccounting) io_acc=${val} ;;
      CPUWeight) cpu_weight=${val} ;;
      CPUQuota) cpu_quota=${val} ;;
      MemoryHigh) mem_high=${val} ;;
      MemoryMax) mem_max=${val} ;;
      MemorySwapMax) mem_swap=${val} ;;
      IOWeight) io_weight=${val} ;;
    esac
  done <"${slice_path}"
  if [[ ${cpu_acc} != "true" || ${mem_acc} != "true" || ${io_acc} != "true" ]]; then
    log "error: slice ${slice_path} must enable CPU, Memory, and IO accounting"
    return 1
  fi
  if ! valid_resource_limits "${cpu_weight}" "${cpu_quota}" "${mem_high}" "${mem_max}" "${mem_swap}" "${io_weight}"; then
    log "error: slice ${slice_path} has out-of-bounds resource limits"
    return 1
  fi
}

# Canonical PATH placing classic-snap gcloud dirs ahead of /snap/bin (after /usr/bin)
# so NoNewPrivileges=true can invoke gcloud directly without going through setuid snap-confine.
backtest_runtime_path() {
  printf '%s\n' '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/google-cloud-cli/current/bin:/snap/google-cloud-sdk/current/bin:/snap/bin'
}

# Ensure a GitHub Actions runner `.path` resolves classic-snap gcloud ahead of /snap/bin.
# Why: `./config.sh` snapshots the interactive shell's PATH into `.path`, overriding
# systemd's EnvironmentFile PATH during workflow runs under NoNewPrivileges=true.
render_runner_path() {
  local current=${1:-}
  if [[ -z ${current} ]]; then
    backtest_runtime_path
    return 0
  fi
  local -a parts=() out=()
  local entry seen=0
  IFS=':' read -r -a parts <<<"${current}"
  for entry in "${parts[@]}"; do
    [[ -z ${entry} || ${entry} == /snap/google-cloud-cli/current/bin || ${entry} == /snap/google-cloud-sdk/current/bin ]] && continue
    if [[ ${entry} == /snap/bin && ${seen} -eq 0 ]]; then
      out+=(/snap/google-cloud-cli/current/bin /snap/google-cloud-sdk/current/bin)
      seen=1
    fi
    out+=("${entry}")
  done
  if [[ ${seen} -eq 0 ]]; then
    out+=(/snap/google-cloud-cli/current/bin /snap/google-cloud-sdk/current/bin)
  fi
  (IFS=':'; printf '%s\n' "${out[*]}")
}

# Render non-secret runtime environment for /etc/forecast-backtest/config.env.
render_config_env() {
  if ! valid_bucket_uri "$1"; then
    log "error: invalid GCS bucket URI '$1'"
    return 1
  fi
  local artifact_bucket runtime_path
  artifact_bucket=$(artifact_bucket_uri "$1")
  runtime_path=$(backtest_runtime_path)
  local data_dir=${2:-/var/lib/forecast-data} backtest_dir=${3:-/var/lib/forecast-backtest}
  cat <<EOF
FORECAST_DATA_DIR=${data_dir}
FORECAST_BACKTEST_DIR=${backtest_dir}
FORECAST_ARTIFACT_BUCKET=${artifact_bucket}
CLOUDSDK_CONFIG=${backtest_dir}/.gcloud
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
PATH=${runtime_path}
EOF
}

# Render forecast-backtest-runner.service from its template for the given runner directory.
render_runner_service() {
  local template=$1 runner_dir=${2:-/home/forecast-backtest/actions-runner}
  if [[ ! -f ${template} ]]; then
    log "error: runner service template not found: ${template}"
    return 1
  fi
  if ! valid_runner_dir "${runner_dir}"; then
    log "error: invalid runner directory '${runner_dir}'"
    return 1
  fi
  local line
  while IFS= read -r line || [[ -n ${line} ]]; do
    printf '%s\n' "${line//@@RUNNER_DIR@@/${runner_dir}}"
  done <"${template}"
}

# Map `uname -m` to GitHub Actions runner release architecture naming.
runner_arch() {
  local machine=${1:-}
  [[ -n ${machine} ]] || machine=$(uname -m)
  case "${machine}" in
    x86_64) printf 'x64\n' ;;
    aarch64|arm64) printf 'arm64\n' ;;
    *) log "error: unsupported architecture '${machine}'"; return 1 ;;
  esac
}

# Extract verified `<download_url>\t<sha256>` for the target arch from GitHub Releases JSON on stdin.
parse_runner_release() {
  local arch=$1
  python3 -c '
import json, re, sys
arch = sys.argv[1]
pat = re.compile(rf"actions-runner-linux-{re.escape(arch)}-[0-9.]+\.tar\.gz")
for asset in json.load(sys.stdin).get("assets", ()):
    if pat.fullmatch(asset.get("name", "")):
        url = asset.get("browser_download_url", "")
        sha = (asset.get("digest") or "").removeprefix("sha256:")
        if url.startswith("https://github.com/actions/runner/releases/download/") and re.fullmatch(r"[0-9a-f]{64}", sha):
            print(f"{url}\t{sha}")
            raise SystemExit(0)
raise SystemExit(1)
' "${arch}"
}

# Print the post-setup guidance message reflecting whether the runner is already registered.
next_step_message() {
  if [[ -s $1/.runner ]]; then
    printf 'done. GitHub runner already registered under forecast-backtest.\n'
  else
    printf 'done. Next: register the GitHub runner under forecast-backtest (see infra/forecast-backtest/README.md).\n'
  fi
}
