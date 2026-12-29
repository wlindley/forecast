#!/usr/bin/env bash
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

append_non_push_spec_args() {
  local -n _dst=$1
  if [[ -n ${BT_SPEC_PATH:-} ]]; then
    _dst+=(--spec "${BT_SPEC_PATH}")
    return
  fi
  local default_horizon="3600"
  [[ ${BT_EVENT_NAME:-} == "schedule" ]] && default_horizon="all"
  _dst+=(
    --mode "${BT_MODE:-verify}"
    --models "${BT_MODELS:-all}"
    --series "${BT_SERIES:-canonical}"
    --horizon-seconds "${BT_HORIZON_SECONDS:-${default_horizon}}"
    --mc-trials "${BT_MC_TRIALS:-0}"
  )
  if [[ -n ${BT_START_DATE:-} ]]; then _dst+=(--start-date "${BT_START_DATE}"); fi
  if [[ -n ${BT_END_DATE:-} ]]; then _dst+=(--end-date "${BT_END_DATE}"); fi
}

run_push_passes() {
  local py=$1 out_dir=$2 run_id=$3 prev_snap=$4 raw_snap=$5
  shift 5
  local base_args=("$@") diff_range pass_mode pass_prev args
  diff_range="$(resolve_push_diff_range)"

  for pass_mode in verify train_and_verify; do
    pass_prev="${prev_snap}"
    [[ -s ${raw_snap} ]] && pass_prev="${raw_snap}"
    args=(
      "${base_args[@]}"
      --out-dir "${out_dir}/${pass_mode}" --run-id "${run_id}-${pass_mode}"
      --mode "${pass_mode}" --models changed --changed-since "${diff_range}"
      --series "canonical" --horizon-seconds 3600 --merge-leaderboard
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
  append_non_push_spec_args args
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
    -m backtesting run --data-dir "${FORECAST_DATA_DIR}"
    --artifacts-dir "${FORECAST_BACKTEST_DIR}/artifacts"
    --lock-path "${FORECAST_BACKTEST_DIR}/run.lock"
    --snapshot-out "${raw_snap}" --summary-md "${summary_md}"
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
  printf 'out_dir=%s\nsnap_dir=%s\nsummary_md=%s\nhas_results=%s\n' \
    "${out_dir}" "${snap_dir}" "${summary_md}" "${has_results}" >> "${GITHUB_OUTPUT}"
}

cmd_publish() {
  local has_snap="false" f
  if [[ -n ${SNAP_DIR:-} ]]; then
    for f in "${SNAP_DIR}"/snapshots/models*/latest.json; do
      [[ -s ${f} ]] && has_snap="true" && break
    done
  fi
  if [[ ${has_snap} == "true" ]]; then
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

fetch_prev_horizon_snapshots() {
  local prev_dir=$1 slug
  mkdir -p "${prev_dir}"
  for slug in 1h 1w 1m; do
    fetch_status_data_file "snapshots/models_${slug}/latest.json" "${prev_dir}/models_${slug}.json"
  done
}

import_horizon_snapshots() {
  local py=$1 horizon_snap_dir=$2 snap_dir=$3 file sec imported=0
  for file in "${horizon_snap_dir}"/models_*.json; do
    [[ -s ${file} ]] || continue
    sec="$(basename "${file}" .json)"
    "${py}" -m status_page import-external --section "${sec}" --file "${file}" --traces-dir "${horizon_snap_dir}/traces" --history-dir "${snap_dir}" >&2
    imported=$((imported + 1))
  done
  printf '%s\n' "${imported}"
}

cmd_prepare() {
  prepare_venv
  local py="${FORECAST_BACKTEST_DIR}/venv/bin/python"
  local run_id="${BT_RESUME_RUN_ID:-gha-${GITHUB_RUN_ID}}"
  local bundle_dir="${RUNNER_TEMP}/slice-bundle"
  local summary_md="${RUNNER_TEMP}/backtest-prepare-summary.md"
  rm -rf "${bundle_dir}" "${summary_md}"
  mkdir -p "${bundle_dir}"

  local args=(
    -m backtesting prepare-shards --bundle-dir "${bundle_dir}"
    --event-name "${BT_EVENT_NAME:-workflow_dispatch}" --run-id "${run_id}"
    --data-dir "${FORECAST_DATA_DIR}" --artifacts-dir "${FORECAST_BACKTEST_DIR}/artifacts"
    --summary-md "${summary_md}"
  )
  [[ -n ${FORECAST_ARTIFACT_BUCKET:-} ]] && args+=(--artifact-bucket "${FORECAST_ARTIFACT_BUCKET}")
  if [[ ${BT_EVENT_NAME:-} == "push" ]]; then
    args+=(--changed-since "$(resolve_push_diff_range)" --series "canonical")
  else
    append_non_push_spec_args args
  fi

  "${py}" "${args[@]}"
  [[ -s ${summary_md} ]] && cat "${summary_md}" >> "${GITHUB_STEP_SUMMARY}"
  local matrix has_shards="false"
  matrix="$(cat "${bundle_dir}/matrix.json")"
  [[ ${matrix} != '{"include":[]}' ]] && has_shards="true"
  printf 'bundle_dir=%s\nhas_shards=%s\nmatrix=%s\n' "${bundle_dir}" "${has_shards}" "${matrix}" >> "${GITHUB_OUTPUT}"
}

prune_old_runs() {
  local runs_dir=$1 keep=${2:-3} current_id=${3:-} kept=0 dir
  [[ -d ${runs_dir} ]] || return 0
  if [[ -n ${current_id} && -d "${runs_dir}/${current_id}" ]]; then
    kept=1
  fi
  while IFS= read -r dir; do
    [[ -n ${dir} ]] || continue
    [[ -n ${current_id} && "$(basename "${dir}")" == "${current_id}" ]] && continue
    if [[ ${kept} -lt ${keep} ]]; then
      kept=$((kept + 1))
    else
      rm -rf "${dir}"
    fi
  done < <(find "${runs_dir}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -rn | awk '{sub(/^[^ ]+ /, ""); print}')
}

cmd_evaluate() {
  local bundle_dir="${BT_BUNDLE_DIR:-${RUNNER_TEMP}/slice-bundle}"
  local shard_id="${BT_SHARD_ID:?BT_SHARD_ID is required}"
  local out_dir="${RUNNER_TEMP}/shard-out/${shard_id}"
  rm -rf "${out_dir}"
  mkdir -p "${out_dir}"
  pip install --quiet -r requirements.txt
  python3 -m backtesting run-shard --bundle-dir "${bundle_dir}" --shard-id "${shard_id}" --out-dir "${out_dir}"
  [[ -s "${out_dir}/traces.json" ]] && rm -f "${out_dir}/predictions.csv"
  printf 'out_dir=%s\n' "${out_dir}" >> "${GITHUB_OUTPUT}"
}

cmd_merge_publish() {
  prepare_venv
  local py="${FORECAST_BACKTEST_DIR}/venv/bin/python"
  local run_id="${BT_RESUME_RUN_ID:-gha-${GITHUB_RUN_ID}}"
  local bundle_dir="${BT_BUNDLE_DIR:-${RUNNER_TEMP}/slice-bundle}"
  local shards_dir="${BT_SHARDS_DIR:-${RUNNER_TEMP}/shards}"
  local out_dir="${FORECAST_BACKTEST_DIR}/runs/${run_id}"
  local prev_snap="${RUNNER_TEMP}/prev-models-latest.json"
  local raw_snap="${RUNNER_TEMP}/models-snapshot.json"
  local prev_horizon_dir="${RUNNER_TEMP}/prev-horizon-snapshots"
  local horizon_snap_dir="${RUNNER_TEMP}/horizon-snapshots"
  local snap_dir="${RUNNER_TEMP}/status-data"
  local summary_md="${RUNNER_TEMP}/backtest-summary.md"

  fetch_status_data_file "snapshots/models/latest.json" "${prev_snap}"
  rm -rf "${snap_dir}" "${raw_snap}" "${summary_md}" "${prev_horizon_dir}" "${horizon_snap_dir}"
  mkdir -p "${out_dir}" "${snap_dir}" "${horizon_snap_dir}"
  fetch_prev_horizon_snapshots "${prev_horizon_dir}"

  local args=(
    -m backtesting merge-shards --bundle-dir "${bundle_dir}" --shards-dir "${shards_dir}"
    --out-dir "${out_dir}" --artifacts-dir "${FORECAST_BACKTEST_DIR}/artifacts"
    --snapshot-out "${raw_snap}" --snapshot-dir "${horizon_snap_dir}"
    --previous-snapshot-dir "${prev_horizon_dir}" --summary-md "${summary_md}" --allow-partial --merge-leaderboard
  )
  [[ -n ${FORECAST_ARTIFACT_BUCKET:-} ]] && args+=(--artifact-bucket "${FORECAST_ARTIFACT_BUCKET}")
  [[ -s ${prev_snap} ]] && args+=(--previous-snapshot "${prev_snap}")
  "${py}" "${args[@]}"

  local has_results="false" h_count=0
  if [[ -s ${raw_snap} ]]; then
    has_results="true"
    "${py}" -m status_page import-external --section models --file "${raw_snap}" --traces-dir "${horizon_snap_dir}/traces" --history-dir "${snap_dir}"
  fi
  h_count="$(import_horizon_snapshots "${py}" "${horizon_snap_dir}" "${snap_dir}")"
  [[ ${h_count} -gt 0 ]] && has_results="true"
  if [[ ${has_results} == "true" ]]; then
    SNAP_DIR="${snap_dir}" SUMMARY_MD="${summary_md}" cmd_publish
  fi
  prune_old_runs "${FORECAST_BACKTEST_DIR}/runs" "${BT_KEEP_RUNS:-3}" "${run_id}"
  [[ -s ${summary_md} ]] && cat "${summary_md}" >> "${GITHUB_STEP_SUMMARY}"
  printf 'out_dir=%s\nhas_results=%s\n' "${out_dir}" "${has_results}" >> "${GITHUB_OUTPUT}"
}

main() {
  local subcmd=${1:-}
  case "${subcmd}" in
    run) cmd_run ;;
    publish) cmd_publish ;;
    prepare) cmd_prepare ;;
    evaluate) cmd_evaluate ;;
    merge-publish) cmd_merge_publish ;;
    *)
      echo "usage: backtest.sh <run|publish|prepare|evaluate|merge-publish>" >&2
      return 2
      ;;
  esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
