#!/usr/bin/env bash
set -euo pipefail

DATA_USER="${FORECAST_DATA_USER:-forecast-data}"
DATA_DIR="${FORECAST_DATA_DIR:-/var/lib/forecast-data}"
CURRENT_DIR="${FORECAST_CURRENT_DIR:-/opt/forecast-data/current}"
CONFIG_ENV="${FORECAST_CONFIG_ENV:-/etc/forecast-data/config.env}"
SECRET_ENV="${FORECAST_SECRET_ENV:-/etc/forecast-data/env}"
START_DATE="2020-09-10"
WORKERS="4"
SKIP_PRE_BACKUP="0"
SKIP_POST_BACKUP="0"
DRY_RUN="0"
TIMERS_STOPPED="0"

TIMERS=(
  forecast-data-poll-nz.timer
  forecast-data-reconcile.timer
  forecast-data-backup.timer
)

SERVICES=(
  forecast-data-poll-nz.service
  forecast-data-reconcile.service
  forecast-data-backup.service
)

usage() {
  cat >&2 <<'EOF'
usage: cleanup-nz-emi-data.sh [--start YYYY-MM-DD] [--workers N] [--skip-pre-backup] [--skip-post-backup] [--dry-run]
EOF
  exit 2
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --start)
        [[ $# -ge 2 ]] || usage
        START_DATE="$2"
        shift 2
        ;;
      --workers)
        [[ $# -ge 2 ]] || usage
        WORKERS="$2"
        shift 2
        ;;
      --skip-pre-backup)
        SKIP_PRE_BACKUP="1"
        shift
        ;;
      --skip-post-backup)
        SKIP_POST_BACKUP="1"
        shift
        ;;
      --dry-run)
        DRY_RUN="1"
        shift
        ;;
      *)
        usage
        ;;
    esac
  done
  [[ "${START_DATE}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || { echo "invalid --start date: ${START_DATE}" >&2; exit 2; }
  [[ "${WORKERS}" =~ ^[1-9][0-9]*$ ]] || { echo "invalid --workers: ${WORKERS}" >&2; exit 2; }
}

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %s\n' "$*"
    return 0
  fi
  "$@"
}

run_as_data_user() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] sudo -u %s %s\n' "${DATA_USER}" "$*"
    return 0
  fi
  sudo -u "${DATA_USER}" bash -euo pipefail -c '
    set -a
    source "$1"
    if [[ -r "$2" ]]; then source "$2"; fi
    set +a
    shift 2
    exec "$@"
  ' -- "${CONFIG_ENV}" "${SECRET_ENV}" "$@"
}

restart_timers_if_stopped() {
  if [[ "${TIMERS_STOPPED}" == "1" ]]; then
    run_cmd systemctl start "${TIMERS[@]}" || true
    TIMERS_STOPPED="0"
  fi
}

stop_timers_and_wait() {
  run_cmd systemctl stop "${TIMERS[@]}"
  TIMERS_STOPPED="1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  local svc waited
  for svc in "${SERVICES[@]}"; do
    waited=0
    while systemctl is-active --quiet "${svc}"; do
      if [[ "${waited}" -ge 300 ]]; then
        echo "timed out waiting for ${svc} to stop" >&2
        exit 1
      fi
      sleep 2
      waited=$((waited + 2))
    done
  done
}

purge_nz_emi_storage() {
  local py_bin="${CURRENT_DIR}/venv/bin/python"
  run_as_data_user rm -rf \
    "${DATA_DIR}/parquet/observations/source=nz_emi" \
    "${DATA_DIR}/parquet/covariates/source=nz_emi"
  local purge_py
  purge_py="
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=30.0) as con:
    con.execute(\"DELETE FROM live_observations WHERE source = 'nz_emi'\")
    con.execute(\"DELETE FROM live_covariates WHERE source = 'nz_emi'\")
    con.execute(\"DELETE FROM checkpoints WHERE source = 'nz_emi' AND scope IN ('backfill_day', 'reconcile_day', 'poll_cursor')\")
    con.execute(\"DELETE FROM reconciliation_audit WHERE source = 'nz_emi'\")
"
  run_as_data_user "${py_bin}" -c "${purge_py}" "${DATA_DIR}/state.sqlite"
}

verify_no_nz_spikes() {
  local py_bin="${CURRENT_DIR}/venv/bin/python"
  local check_py
  check_py="
from forecast_data.storage import DuckDbParquetStore
store = DuckDbParquetStore('${DATA_DIR}')
with store.open_query_connection() as con:
    row = con.execute('''
        WITH totals AS (
            SELECT timestamp_utc, SUM(load_kw) AS total_kw
            FROM v_observations
            WHERE source = 'nz_emi' AND NOT is_missing
            GROUP BY timestamp_utc
        )
        SELECT COUNT(*), ROUND(MIN(total_kw), 0), ROUND(MAX(total_kw), 0),
               COUNT(*) FILTER (WHERE total_kw > 7500000)
        FROM totals
    ''').fetchone()
print('nz_emi summary (slots, min_kw, max_kw, over_7_5gw):', row)
assert row is not None and row[0] > 0 and row[3] == 0, f'Unexpected NZ spike check result: {row}'
"
  run_as_data_user "${py_bin}" -c "${check_py}"
}

validate_environment() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  [[ "${EUID}" -eq 0 ]] || { echo "must be run as root (use sudo)" >&2; exit 1; }
  [[ -r "${CONFIG_ENV}" ]] || { echo "missing ${CONFIG_ENV}" >&2; exit 1; }
  [[ -x "${CURRENT_DIR}/venv/bin/python" ]] || { echo "missing ${CURRENT_DIR}/venv/bin/python" >&2; exit 1; }
  [[ -f "${DATA_DIR}/state.sqlite" ]] || { echo "missing ${DATA_DIR}/state.sqlite" >&2; exit 1; }
}

main() {
  parse_args "$@"
  validate_environment
  trap restart_timers_if_stopped EXIT
  local py_bin="${CURRENT_DIR}/venv/bin/python"

  if [[ "${SKIP_PRE_BACKUP}" == "0" ]]; then
    run_as_data_user "${py_bin}" -m forecast_data.cli backup
  fi
  stop_timers_and_wait
  purge_nz_emi_storage
  run_as_data_user "${py_bin}" -m forecast_data.cli backfill --source nz_emi --start "${START_DATE}" --workers "${WORKERS}"
  if [[ "${DRY_RUN}" == "1" || -s "${SECRET_ENV}" ]]; then
    run_as_data_user "${py_bin}" -m forecast_data.cli poll --source nz_emi --lookback-minutes 1440
  fi
  run_as_data_user "${py_bin}" -m forecast_data.cli verify
  verify_no_nz_spikes
  if [[ "${SKIP_POST_BACKUP}" == "0" ]]; then
    run_as_data_user "${py_bin}" -m forecast_data.cli backup
  fi
  restart_timers_if_stopped
  echo "NZ EMI cleanup complete."
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
