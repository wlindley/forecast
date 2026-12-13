#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/backtest.yml`.
#
# User docs:
#   Subcommands:
#     bash infra/workflows/backtest.sh run
#       Prepares the isolated venv, fetches the prior `models` snapshot from
#       `status-data`, runs incremental (on `push`) or full/dispatch backtests,
#       stages `snapshots/models/latest.json`, writes `$GITHUB_STEP_SUMMARY`,
#       and emits `out_dir`, `snap_dir`, `summary_md`, `has_results` outputs.
#     bash infra/workflows/backtest.sh publish
#       Pushes the staged `models` snapshot to `status-data` and comments the
#       markdown summary on the merged PR when `BT_EVENT_NAME=push`.
#
# Maintainer docs:
#   Split into `run` and `publish` so `actions/upload-artifact@v4` executes
#   between them in the workflow YAML. Runs on the self-hosted
#   `forecast-backtest` runner.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib.sh
source "${SCRIPT_DIR}/lib.sh"

prepare_venv() {
  local venv="${FORECAST_BACKTEST_DIR}/venv"
  [[ -x ${venv}/bin/python ]] || python3 -m venv "${venv}"
  "${venv}/bin/pip" install --quiet --upgrade -r requirements.txt
}

resolve_push_diff_range() {
  if [[ -n ${BT_PUSH_BEFORE:-} && ${BT_PUSH_BEFORE} != "0000000000000000000000000000000000000000" ]]; then
    printf '%s..%s\n' "${BT_PUSH_BEFORE}" "${GITHUB_SHA}"
  else
    printf 'HEAD~1..HEAD\n'
  fi
}

run_push_passes() {
  local py=$1 out_dir=$2 run_id=$3 prev_snap=$4 raw_snap=$5
  shift 5
  local base_args=("$@")
  local diff_range pass_mode pass_prev args
  diff_range="$(resolve_push_diff_range)"

  for pass_mode in verify train_and_verify; do
    pass_prev="${prev_snap}"
    [[ -s ${raw_snap} ]] && pass_prev="${raw_snap}"
    args=(
      "${base_args[@]}"
      --out-dir "${out_dir}/${pass_mode}"
      --run-id "${run_id}-${pass_mode}"
      --mode "${pass_mode}"
      --models changed
      --changed-since "${diff_range}"
      --series "heatpump/fleet_total,nz_emi/total/NZ"
      --horizon-seconds 3600
      --merge-leaderboard
    )
    [[ -s ${pass_prev} ]] && args+=(--previous-snapshot "${pass_prev}")
    "${py}" "${args[@]}"
  done
}

run_non_push() {
  local py=$1 out_dir=$2 run_id=$3 prev_snap=$4
  shift 4
  local args=("$@" --out-dir "${out_dir}")
  [[ -s ${prev_snap} ]] && args+=(--previous-snapshot "${prev_snap}")

  if [[ -n ${BT_RESUME_RUN_ID:-} ]]; then
    args+=(--resume-run-id "${BT_RESUME_RUN_ID}")
  else
    args+=(--run-id "${run_id}")
  fi

  if [[ -n ${BT_SPEC_PATH:-} ]]; then
    args+=(--spec "${BT_SPEC_PATH}")
  else
    args+=(
      --mode "${BT_MODE:-verify}"
      --models "${BT_MODELS:-all}"
      --series "${BT_SERIES:-heatpump/fleet_total,nz_emi/total/NZ}"
      --horizon-seconds "${BT_HORIZON_SECONDS:-3600}"
      --mc-trials "${BT_MC_TRIALS:-0}"
    )
    [[ -n ${BT_START_DATE:-} ]] && args+=(--start-date "${BT_START_DATE}")
    [[ -n ${BT_END_DATE:-} ]] && args+=(--end-date "${BT_END_DATE}")
  fi

  "${py}" "${args[@]}"
}

cmd_run() {
  prepare_venv

  local py="${FORECAST_BACKTEST_DIR}/venv/bin/python"
  local run_id="${BT_RESUME_RUN_ID:-gha-${GITHUB_RUN_ID}}"
  local out_dir="${FORECAST_BACKTEST_DIR}/runs/${run_id}"
  local prev_snap="${RUNNER_TEMP}/prev-models-latest.json"
  local raw_snap="${RUNNER_TEMP}/models-snapshot.json"
  local snap_dir="${RUNNER_TEMP}/status-data"
  local summary_md="${RUNNER_TEMP}/backtest-summary.md"

  fetch_status_data_file "snapshots/models/latest.json" "${prev_snap}"
  rm -rf "${snap_dir}" "${raw_snap}" "${summary_md}"
  mkdir -p "${out_dir}" "${snap_dir}"

  local base_args=(
    -m backtesting run
    --data-dir "${FORECAST_DATA_DIR}"
    --artifacts-dir "${FORECAST_BACKTEST_DIR}/artifacts"
    --lock-path "${FORECAST_BACKTEST_DIR}/run.lock"
    --snapshot-out "${raw_snap}"
    --summary-md "${summary_md}"
  )
  [[ -n ${FORECAST_ARTIFACT_BUCKET:-} ]] && base_args+=(--artifact-bucket "${FORECAST_ARTIFACT_BUCKET}")

  if [[ ${BT_EVENT_NAME:-} == "push" ]]; then
    run_push_passes "${py}" "${out_dir}" "${run_id}" "${prev_snap}" "${raw_snap}" "${base_args[@]}"
  else
    run_non_push "${py}" "${out_dir}" "${run_id}" "${prev_snap}" "${base_args[@]}"
  fi

  local has_results="false"
  if [[ -s ${raw_snap} ]]; then
    has_results="true"
    "${py}" -m status_page import-external --section models --file "${raw_snap}" --history-dir "${snap_dir}"
  fi
  [[ -s ${summary_md} ]] && cat "${summary_md}" >> "${GITHUB_STEP_SUMMARY}"
  {
    echo "out_dir=${out_dir}"
    echo "snap_dir=${snap_dir}"
    echo "summary_md=${summary_md}"
    echo "has_results=${has_results}"
  } >> "${GITHUB_OUTPUT}"
}

cmd_publish() {
  local staged_snap="${SNAP_DIR:-}/snapshots/models/latest.json"
  if [[ -n ${SNAP_DIR:-} && -s ${staged_snap} ]]; then
    push_status_data "${SNAP_DIR}" "Update backtest models snapshot (${GITHUB_RUN_ID})"
  fi

  if [[ ${BT_EVENT_NAME:-} == "push" ]]; then
    local pr_num
    pr_num="$(gh api "repos/${GITHUB_REPOSITORY}/commits/${GITHUB_SHA}/pulls" --jq '.[0].number // empty' || true)"
    if [[ -n ${pr_num} && -s ${SUMMARY_MD:-} ]]; then
      gh pr comment "${pr_num}" --body-file "${SUMMARY_MD}"
    fi
  fi
}

main() {
  local subcmd=${1:-}
  case "${subcmd}" in
    run) cmd_run ;;
    publish) cmd_publish ;;
    *)
      echo "usage: backtest.sh <run|publish>" >&2
      return 2
      ;;
  esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
