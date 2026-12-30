from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path
import shutil
from typing import Any

from forecast_common.files import atomic_write_text
from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS, GcsCliObjectStore, ObjectStore
from forecasting import (
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    ForecasterRegistry,
    LocalForecasterStore,
    default_registry,
    format_horizon_slug,
)

from backtesting.candidates import CandidatePublishSummary, publish_candidates
from backtesting.incremental import (
    IncrementalPlan,
    format_incremental_skip_markdown,
)
from backtesting.runner import BacktestRunner
from backtesting.sharding import (
    SHARD_PLAN_SCHEMA_VERSION,
    PassPlan,
    ShardMergeResult,
    ShardedRunPlan,
    merge_pass_results,
    partition_compatible_models,
    plan_shards,
)
from backtesting.slice_bundle import bundle_artifacts_dir, export_slice_bundle, load_slice_bundle
from backtesting.snapshot import (
    TRACES_FILENAME,
    build_models_snapshot,
    extract_traces_from_csv,
    format_run_markdown,
    load_traces_file,
    models_section_id,
    split_models_traces,
    write_models_snapshot,
    write_trace_shards,
    write_traces_file,
)
from backtesting.specs import ExperimentSpec, RunMode
from backtesting.staging import StagingConfig, open_bounded_duckdb_loader

PLAN_FILENAME = "plan.json"
MATRIX_FILENAME = "matrix.json"


def add_sharded_subcommands(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    add_spec_args: Any,
) -> None:
    p_prep = sub.add_parser("prepare-shards", help="Plan shards and export a leak-free aggregate slice bundle.")
    add_spec_args(p_prep)
    _add_prepare_runtime_args(p_prep)
    p_shard = sub.add_parser("run-shard", help="Execute a single shard offline from an exported slice bundle.")
    p_shard.add_argument("--bundle-dir", type=Path, required=True)
    p_shard.add_argument("--shard-id", required=True)
    p_shard.add_argument("--out-dir", type=Path, required=True)
    p_shard.add_argument("--json", action="store_true", dest="as_json")
    p_merge = sub.add_parser("merge-shards", help="Merge shard outputs, build snapshot, and publish candidates.")
    _add_merge_runtime_args(p_merge)


def _add_prepare_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--event-name", default="workflow_dispatch")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--artifact-bucket", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--resume-run-id", default=None)
    p.add_argument("--merge-leaderboard", action="store_true")
    p.add_argument("--summary-md", type=Path, default=None)
    p.add_argument("--duckdb-memory-limit-mb", type=int, default=256)
    p.add_argument("--duckdb-threads", type=int, default=1)
    p.add_argument("--chunk-days", type=int, default=14)
    p.add_argument("--json", action="store_true", dest="as_json")


def _add_merge_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--artifact-bucket", default=None)
    p.add_argument("--snapshot-out", type=Path, default=None)
    p.add_argument("--previous-snapshot", type=Path, default=None)
    p.add_argument("--snapshot-dir", type=Path, default=None)
    p.add_argument("--previous-snapshot-dir", type=Path, default=None)
    p.add_argument("--merge-leaderboard", action="store_true")
    p.add_argument("--summary-md", type=Path, default=None)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--no-publish-candidates", action="store_true")
    p.add_argument("--json", action="store_true", dest="as_json")


def _append_md(path: Path | None, text: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sep = "\n" if path.is_file() and path.stat().st_size > 0 else ""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(sep + text)


def _make_pass_args(args: argparse.Namespace, mode_name: str) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    ns.mode = mode_name
    ns.models = "changed"
    ns.spec = None
    ns.series = args.series or "canonical"
    ns.horizon_seconds = CANONICAL_HORIZON_SECONDS if args.horizon_seconds is None else args.horizon_seconds
    ns.target_quantile = CANONICAL_TARGET_QUANTILE if args.target_quantile is None else args.target_quantile
    return ns


def _build_pass_for_spec(
    pass_name: str, pass_run_id: str, spec: ExperimentSpec, *,
    merge_leaderboard: bool, inc: IncrementalPlan | None, deps: Any, forecaster_store: LocalForecasterStore | None,
) -> PassPlan | None:
    compat, skipped = partition_compatible_models(
        spec.models, spec.horizons_seconds, deps.forecaster_registry, forecaster_store=forecaster_store,
    )
    if not compat:
        return None
    filtered_spec = replace(spec, models=compat)
    shards = plan_shards(filtered_spec, deps.forecaster_registry, pass_name=pass_name, forecaster_store=forecaster_store)
    return PassPlan(pass_name, pass_run_id, filtered_spec, merge_leaderboard, inc, shards, skipped)


def _build_push_passes(
    args: argparse.Namespace, run_id: str, deps: Any, helpers: Mapping[str, Any],
    artifact_bucket: str | None, obj_store: ObjectStore | None, forecaster_store: LocalForecasterStore | None,
) -> tuple[PassPlan, ...]:
    passes: list[PassPlan] = []
    for pass_mode in ("verify", "train_and_verify"):
        p_args = _make_pass_args(args, pass_mode)
        inc: IncrementalPlan | None = helpers["plan_if_incremental"](p_args, deps, artifact_bucket, obj_store)
        if inc is not None and inc.is_empty:
            _append_md(args.summary_md, format_incremental_skip_markdown(inc))
            continue
        spec: ExperimentSpec = helpers["build_adhoc_spec"](
            p_args, deps.clock, deps.forecaster_registry, forecaster_store, plan=inc
        )
        plan = _build_pass_for_spec(
            pass_mode, f"{run_id}-{pass_mode}", spec,
            merge_leaderboard=True, inc=inc, deps=deps, forecaster_store=forecaster_store,
        )
        if plan is not None:
            passes.append(plan)
    return tuple(passes)


def _build_adhoc_pass(
    args: argparse.Namespace, pass_name: str, pass_run_id: str, deps: Any, helpers: Mapping[str, Any],
    artifact_bucket: str | None, obj_store: ObjectStore | None, forecaster_store: LocalForecasterStore | None,
) -> PassPlan | None:
    inc: IncrementalPlan | None = helpers["plan_if_incremental"](args, deps, artifact_bucket, obj_store)
    if inc is not None and inc.is_empty:
        _append_md(args.summary_md, format_incremental_skip_markdown(inc))
        return None
    spec: ExperimentSpec = helpers["build_adhoc_spec"](
        args, deps.clock, deps.forecaster_registry, forecaster_store, plan=inc
    )
    return _build_pass_for_spec(
        pass_name, pass_run_id, spec,
        merge_leaderboard=bool(args.merge_leaderboard), inc=inc, deps=deps, forecaster_store=forecaster_store,
    )


def _build_non_push_passes(
    args: argparse.Namespace, run_id: str, deps: Any, helpers: Mapping[str, Any],
    artifact_bucket: str | None, obj_store: ObjectStore | None, forecaster_store: LocalForecasterStore | None,
) -> tuple[PassPlan, ...]:
    if args.spec is not None:
        spec: ExperimentSpec = helpers["load_file_spec"](args)
        plan = _build_pass_for_spec(
            "main", run_id, spec,
            merge_leaderboard=bool(args.merge_leaderboard), inc=None, deps=deps, forecaster_store=forecaster_store,
        )
        return () if plan is None else (plan,)
    horizons: tuple[int, ...] = helpers["parse_horizons_arg"](args.horizon_seconds)
    if len(horizons) == 1:
        plan = _build_adhoc_pass(args, "main", run_id, deps, helpers, artifact_bucket, obj_store, forecaster_store)
        return () if plan is None else (plan,)
    passes: list[PassPlan] = []
    for h in horizons:
        h_args = argparse.Namespace(**vars(args))
        h_args.horizon_seconds = str(h)
        pass_name = f"h{format_horizon_slug(h)}"
        plan = _build_adhoc_pass(
            h_args, pass_name, f"{run_id}-{pass_name}", deps, helpers, artifact_bucket, obj_store, forecaster_store,
        )
        if plan is not None:
            passes.append(plan)
    return tuple(passes)


def _build_schedule_passes(
    args: argparse.Namespace, run_id: str, deps: Any, helpers: Mapping[str, Any],
    artifact_bucket: str | None, obj_store: ObjectStore | None, forecaster_store: LocalForecasterStore | None,
) -> tuple[PassPlan, ...]:
    horizons: tuple[int, ...] = helpers["parse_horizons_arg"](args.horizon_seconds)
    modes = ("verify", "train_and_verify") if deps.forecaster_registry.trainable_names else ("verify",)
    passes: list[PassPlan] = []
    for h in horizons:
        slug = format_horizon_slug(h)
        for pass_mode in modes:
            p_args = argparse.Namespace(**vars(args))
            p_args.horizon_seconds = str(h)
            p_args.mode = pass_mode
            p_args.merge_leaderboard = True
            pass_name = f"h{slug}-{pass_mode}"
            plan = _build_adhoc_pass(
                p_args, pass_name, f"{run_id}-{pass_name}", deps, helpers, artifact_bucket, obj_store, forecaster_store,
            )
            if plan is not None:
                passes.append(plan)
    return tuple(passes)


def run_prepare_shards(args: argparse.Namespace, deps: Any, helpers: Mapping[str, Any]) -> int:
    data_dir = helpers["resolve_data_dir"](args.data_dir, deps.env)
    artifacts_dir = helpers["resolve_artifacts_dir"](args.artifacts_dir, deps.env)
    artifact_bucket = args.artifact_bucket or helpers["env_str"](deps.env, "FORECAST_ARTIFACT_BUCKET")
    forecaster_store = LocalForecasterStore(artifacts_dir, deps.forecaster_registry) if artifacts_dir is not None else None
    obj_store = (deps.object_store or GcsCliObjectStore()) if artifact_bucket is not None else None
    run_id, _ = helpers["resolve_run_id"](args, deps.clock)
    if args.event_name == "push":
        passes = _build_push_passes(args, run_id, deps, helpers, artifact_bucket, obj_store, forecaster_store)
    elif args.event_name == "schedule" and args.spec is None:
        passes = _build_schedule_passes(args, run_id, deps, helpers, artifact_bucket, obj_store, forecaster_store)
    else:
        passes = _build_non_push_passes(args, run_id, deps, helpers, artifact_bucket, obj_store, forecaster_store)
    run_plan = ShardedRunPlan(SHARD_PLAN_SCHEMA_VERSION, run_id, args.event_name, passes)
    args.bundle_dir.mkdir(parents=True, exist_ok=True)
    if run_plan.has_shards:
        cfg = StagingConfig(require_pos_int(args.chunk_days, "--chunk-days") * 86400, args.duckdb_threads, args.duckdb_memory_limit_mb)
        loader = open_bounded_duckdb_loader(data_dir, config=cfg)
        export_slice_bundle(
            loader, [p.spec for p in run_plan.passes], args.bundle_dir,
            forecaster_registry=deps.forecaster_registry, forecaster_store=forecaster_store, staging_config=cfg,
        )
    atomic_write_text(args.bundle_dir / PLAN_FILENAME, json.dumps(run_plan.to_dict(), indent=2, sort_keys=True) + "\n")
    atomic_write_text(args.bundle_dir / MATRIX_FILENAME, json.dumps(run_plan.to_matrix_dict(), separators=(",", ":"), sort_keys=True) + "\n")
    _emit_prepare_output(run_plan, args.bundle_dir, as_json=args.as_json, out=deps.out)
    return 0


def _emit_prepare_output(run_plan: ShardedRunPlan, bundle_dir: Path, *, as_json: bool, out: Any) -> None:
    if as_json:
        payload = {
            "run_id": run_plan.run_id, "event_name": run_plan.event_name,
            "has_shards": run_plan.has_shards, "shard_count": len(run_plan.all_shards),
            "bundle_dir": str(bundle_dir), "matrix": run_plan.to_matrix_dict(),
        }
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return
    out.write(f"Prepared {len(run_plan.all_shards)} shards for {run_plan.run_id} in {bundle_dir}\n")


def run_single_shard(args: argparse.Namespace, deps: Any) -> int:
    plan_path = args.bundle_dir / PLAN_FILENAME
    run_plan = ShardedRunPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))
    shard = run_plan.get_shard(args.shard_id)
    loader, manifest = load_slice_bundle(args.bundle_dir)
    reg: ForecasterRegistry = deps.forecaster_registry
    art_dir = args.out_dir / "artifacts" if shard.spec.mode is RunMode.TRAIN_AND_VERIFY else bundle_artifacts_dir(args.bundle_dir)
    store = LocalForecasterStore(art_dir, reg) if (shard.spec.mode is RunMode.TRAIN_AND_VERIFY or manifest.artifact_ids) else None
    runner = BacktestRunner(
        loader, forecaster_registry=reg, generator_registry=deps.generator_registry,
        metric_registry=deps.metric_registry, forecaster_store=store, clock=deps.clock,
    )
    res = runner.run(shard.spec, run_id=f"{run_plan.run_id}-{shard.shard_id}", out_dir=args.out_dir)
    write_traces_file(extract_traces_from_csv(res.predictions_path), args.out_dir / TRACES_FILENAME)
    if args.as_json:
        out_data = {
            "run_id": res.run_id, "shard_id": shard.shard_id, "pass_name": shard.pass_name,
            "result_count": len(res.results), "out_dir": str(args.out_dir),
        }
        deps.out.write(json.dumps(out_data, indent=2, sort_keys=True) + "\n")
    else:
        deps.out.write(f"Shard {shard.shard_id}: {len(res.results)} results -> {args.out_dir}\n")
    return 0


def _discover_shard_dirs(shards_dir: Path, pass_plan: PassPlan) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not shards_dir.is_dir():
        return found
    for shard in pass_plan.shards:
        direct = shards_dir / shard.shard_id
        if (direct / "run_result.json").is_file():
            found[shard.shard_id] = direct
            continue
        for child in sorted(shards_dir.iterdir()):
            if child.is_dir() and child.name.endswith(f"-{shard.shard_id}") and (child / "run_result.json").is_file():
                found[shard.shard_id] = child
                break
    return found


def _sync_trained_artifacts_to_store(
    pass_out_dir: Path, trained_ids: Sequence[str], forecaster_store: LocalForecasterStore | None,
) -> None:
    if not trained_ids or forecaster_store is None:
        return
    for aid in trained_ids:
        src = pass_out_dir / "artifacts" / aid
        dst = forecaster_store.artifact_dir(aid)
        if (src / "manifest.json").is_file() and (src / "payload.bin").is_file():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "manifest.json", dst / "manifest.json")
            shutil.copy2(src / "payload.bin", dst / "payload.bin")


def _publish_merged_candidates(
    args: argparse.Namespace, deps: Any, merge_res: ShardMergeResult,
    artifact_bucket: str | None, forecaster_store: LocalForecasterStore | None, obj_store: ObjectStore | None,
) -> CandidatePublishSummary | None:
    if artifact_bucket is None or args.no_publish_candidates:
        return None
    assert obj_store is not None
    from forecasting import GcsCandidateRegistryStore
    return publish_candidates(
        merge_res.run_result, GcsCandidateRegistryStore(obj_store, artifact_bucket), deps.clock,
        artifact_bucket_uri=artifact_bucket, forecaster_store=forecaster_store, object_store=obj_store,
    )


def _load_optional_json(path: Path | None) -> Mapping[str, Any] | None:
    if path is None or not path.is_file():
        return None
    parsed = json.loads(path.read_text(encoding="utf-8"))
    return parsed if isinstance(parsed, Mapping) else None


def _write_per_horizon_snapshot(
    args: argparse.Namespace, deps: Any, pass_plan: PassPlan, merge_res: ShardMergeResult,
    precomputed_traces: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    if args.snapshot_dir is None or len(pass_plan.spec.horizons_seconds) != 1:
        return
    sec_id = models_section_id(pass_plan.spec.horizons_seconds[0])
    out_file = args.snapshot_dir / f"{sec_id}.json"
    prev_file = (
        out_file if out_file.is_file()
        else (args.previous_snapshot_dir / f"{sec_id}.json" if args.previous_snapshot_dir is not None else None)
    )
    snap = build_models_snapshot(
        merge_res.run_result, deps.clock, precomputed_traces=precomputed_traces,
        previous_snapshot=_load_optional_json(prev_file),
        merge_leaderboard=pass_plan.merge_leaderboard or bool(args.merge_leaderboard),
        failed_models=merge_res.missing_models, section_id=sec_id,
    )
    slim_snap, shards = split_models_traces(snap)
    write_trace_shards(shards, args.snapshot_dir / "traces")
    write_models_snapshot(slim_snap, out_file)


def _write_legacy_models_snapshot(
    args: argparse.Namespace, deps: Any, pass_plan: PassPlan, merge_res: ShardMergeResult,
    precomputed_traces: Sequence[Mapping[str, Any]] | None, prev_snap: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    assert args.snapshot_out is not None
    snap = build_models_snapshot(
        merge_res.run_result, deps.clock, precomputed_traces=precomputed_traces, previous_snapshot=prev_snap,
        merge_leaderboard=pass_plan.merge_leaderboard or bool(args.merge_leaderboard),
        failed_models=merge_res.missing_models,
    )
    shard_sec = models_section_id(pass_plan.spec.horizons_seconds[0]) if len(pass_plan.spec.horizons_seconds) == 1 else None
    slim_snap, shards = split_models_traces(snap, shard_section_id=shard_sec)
    traces_dir = (args.snapshot_dir / "traces") if args.snapshot_dir is not None else (args.snapshot_out.parent / "traces")
    write_trace_shards(shards, traces_dir)
    write_models_snapshot(slim_snap, args.snapshot_out)
    return slim_snap


def _finalize_merged_pass(
    args: argparse.Namespace, deps: Any, pass_plan: PassPlan, merge_res: ShardMergeResult,
    pass_out: Path, prev_snap: Mapping[str, Any] | None, *,
    write_legacy_snapshot: bool,
    artifact_bucket: str | None, forecaster_store: LocalForecasterStore | None, obj_store: ObjectStore | None,
) -> tuple[Mapping[str, Any] | None, CandidatePublishSummary | None]:
    _sync_trained_artifacts_to_store(pass_out, merge_res.trained_artifact_ids, forecaster_store)
    precomputed = load_traces_file(merge_res.traces_path)
    _write_per_horizon_snapshot(args, deps, pass_plan, merge_res, precomputed_traces=precomputed)
    next_prev = (
        _write_legacy_models_snapshot(args, deps, pass_plan, merge_res, precomputed, prev_snap)
        if args.snapshot_out is not None and write_legacy_snapshot else prev_snap
    )
    pub = _publish_merged_candidates(args, deps, merge_res, artifact_bucket, forecaster_store, obj_store)
    inc = pass_plan.incremental_plan
    reasons = None if inc is None else {item.spec.alias: item.reasons for item in inc.selected}
    skipped = () if inc is None else inc.skipped_models
    md = format_run_markdown(
        merge_res.run_result, selected_reasons=reasons, skipped_models=skipped,
        failed_shards=merge_res.failed_shards, missing_models=merge_res.missing_models,
    )
    _append_md(args.summary_md, md)
    return next_prev, pub


def _merge_single_pass(
    args: argparse.Namespace, deps: Any, pass_plan: PassPlan, prev_snap: Mapping[str, Any] | None, *,
    write_legacy_snapshot: bool,
    artifact_bucket: str | None, forecaster_store: LocalForecasterStore | None, obj_store: ObjectStore | None,
) -> tuple[dict[str, Any] | None, Mapping[str, Any] | None]:
    pass_out = args.out_dir if pass_plan.pass_name == "main" else args.out_dir / pass_plan.pass_name
    found = _discover_shard_dirs(args.shards_dir, pass_plan)
    if args.allow_partial and not found:
        return None, prev_snap
    merge_res = merge_pass_results(pass_plan, found, pass_out, allow_partial=bool(args.allow_partial))
    next_prev, pub = _finalize_merged_pass(
        args, deps, pass_plan, merge_res, pass_out, prev_snap,
        write_legacy_snapshot=write_legacy_snapshot,
        artifact_bucket=artifact_bucket, forecaster_store=forecaster_store, obj_store=obj_store,
    )
    summary = {
        "pass_name": pass_plan.pass_name, "run_id": merge_res.run_result.run_id,
        "completed_shards": list(merge_res.completed_shards), "failed_shards": list(merge_res.failed_shards),
        "missing_models": list(merge_res.missing_models), "is_partial": merge_res.is_partial,
        "result_count": len(merge_res.run_result.results),
        "candidate_publish": None if pub is None else pub.to_dict(),
    }
    return summary, next_prev


def run_merge_shards(args: argparse.Namespace, deps: Any, helpers: Mapping[str, Any]) -> int:
    run_plan = ShardedRunPlan.from_dict(json.loads((args.bundle_dir / PLAN_FILENAME).read_text(encoding="utf-8")))
    artifacts_dir = helpers["resolve_artifacts_dir"](args.artifacts_dir, deps.env)
    artifact_bucket = args.artifact_bucket or helpers["env_str"](deps.env, "FORECAST_ARTIFACT_BUCKET")
    forecaster_store = LocalForecasterStore(artifacts_dir, deps.forecaster_registry) if artifacts_dir is not None else None
    if artifact_bucket is not None and not args.no_publish_candidates and forecaster_store is None:
        raise ValueError("--artifact-bucket requires --artifacts-dir (or FORECAST_BACKTEST_DIR)")
    obj_store = (deps.object_store or GcsCliObjectStore()) if artifact_bucket is not None else None
    prev_snap = helpers["load_previous_snapshot"](args.previous_snapshot, args.snapshot_out)
    summaries: list[dict[str, Any]] = []
    single_pass = len(run_plan.passes) == 1
    for pass_plan in run_plan.passes:
        write_legacy = single_pass or CANONICAL_HORIZON_SECONDS in pass_plan.spec.horizons_seconds
        item, prev_snap = _merge_single_pass(
            args, deps, pass_plan, prev_snap, write_legacy_snapshot=write_legacy,
            artifact_bucket=artifact_bucket, forecaster_store=forecaster_store, obj_store=obj_store,
        )
        if item is not None:
            summaries.append(item)
    if run_plan.passes and not summaries:
        raise ValueError("No shard outputs available to merge across any planned pass")
    payload = {"run_id": run_plan.run_id, "passes": summaries, "has_results": bool(summaries)}
    if args.as_json:
        deps.out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    else:
        deps.out.write(f"Merged {len(summaries)} pass(es) for {run_plan.run_id}\n")
    return 0
