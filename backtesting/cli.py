from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, TextIO

from forecast_common.clock import Clock, SystemClock
from forecast_common.subprocess_util import RunCommand, format_cli_error
from forecast_common.validation import require_pos_int
from forecast_data import INTERVAL_SECONDS, GcsCliObjectStore, ObjectStore
from forecasting import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_HORIZON_SECONDS_TUPLE,
    CANONICAL_TARGET_QUANTILE,
    HORIZON_1H_SECONDS,
    HORIZON_1W_SECONDS,
    ForecasterRegistry,
    GcsCandidateRegistryStore,
    LocalForecasterStore,
    SeriesRef,
    default_registry,
    parse_horizon_seconds,
)

from backtesting._sharded_cli import (
    add_sharded_subcommands,
    run_merge_shards,
    run_prepare_shards,
    run_single_shard,
)
from backtesting.candidates import CandidatePublishSummary, publish_candidates
from backtesting.checkpoint import BacktestLockError, CheckpointMismatchError, SqliteCheckpointStore
from backtesting.engine import BacktestRunResult, SeriesModelResult
from backtesting.incremental import (
    IncrementalPlan,
    collect_changed_files,
    format_incremental_skip_markdown,
    plan_incremental_run,
)
from backtesting.metrics import MetricRegistry, default_metric_registry
from backtesting.monte_carlo import SyntheticGeneratorRegistry, default_generator_registry
from backtesting.runner import BacktestRunner, compute_spec_sha256
from backtesting.snapshot import build_models_snapshot, format_run_markdown, write_models_snapshot
from backtesting.specs import (
    ExperimentSpec,
    HistorySubset,
    ModelCandidateSpec,
    ModelKind,
    MonteCarloSpec,
    RunMode,
    WalkForwardPolicy,
    load_experiment_spec,
)
from backtesting.staging import StagingConfig, open_bounded_duckdb_loader

_AD_HOC_FLAGS: tuple[str, ...] = (
    "mode", "models", "series", "start_date", "end_date", "horizon_seconds",
    "target_quantile", "mc_trials", "initial_train_days", "stride_seconds",
    "save_artifact_prefix", "changed_since",
)


@dataclass(frozen=True)
class _CliDeps:
    env: Mapping[str, str]
    clock: Clock
    forecaster_registry: ForecasterRegistry
    generator_registry: SyntheticGeneratorRegistry
    metric_registry: MetricRegistry
    object_store: ObjectStore | None
    run_cmd: RunCommand
    out: TextIO


def _env_str(env: Mapping[str, str], key: str) -> str | None:
    raw = env.get(key, "").strip()
    return raw if raw else None


def _resolve_artifacts_dir(flag: Path | None, env: Mapping[str, str]) -> Path | None:
    if flag is not None:
        return flag
    bt_dir = _env_str(env, "FORECAST_BACKTEST_DIR")
    return Path(bt_dir) / "artifacts" if bt_dir is not None else None


def _add_run_spec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", type=Path, default=None, help="Path to JSON/YAML ExperimentSpec.")
    p.add_argument("--mode", choices=("verify", "train_and_verify", "monte_carlo"), default=None)
    p.add_argument("--models", default=None, help="Comma-separated model names, 'all', 'changed', or artifact:<id>.")
    p.add_argument("--series", default=None, help="Comma-separated source/level[/key] or source:level[:key].")
    p.add_argument("--start-date", default=None, help="UTC start date (YYYY-MM-DD).")
    p.add_argument("--end-date", default=None, help="UTC end date (YYYY-MM-DD).")
    p.add_argument("--horizon-seconds", default=None, help="Forecast horizon(s) in seconds, slugs (1h,1w,1m), or 'all'.")
    p.add_argument("--target-quantile", type=float, default=None, help="Target upper quantile in (0, 1).")
    p.add_argument("--mc-trials", type=int, default=None, help="Monte Carlo trials (monte_carlo mode).")
    p.add_argument("--initial-train-days", type=int, default=None, help="Initial walk-forward train days.")
    p.add_argument("--stride-seconds", type=int, default=None, help="Evaluation origin stride in seconds.")
    p.add_argument("--save-artifact-prefix", default=None, help="Optional prefix for saved artifacts.")
    p.add_argument("--changed-since", default=None, help="Git diff range (e.g. HEAD~1..HEAD) for --models changed.")
    p.add_argument("--repo-root", type=Path, default=None, help="Repository root for --changed-since path mapping.")


def _add_run_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", type=Path, default=None, help="Parquet data dir (default $FORECAST_DATA_DIR).")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for results and checkpoints.")
    p.add_argument("--artifacts-dir", type=Path, default=None, help="LocalForecasterStore root dir.")
    p.add_argument("--artifact-bucket", default=None, help="GCS URI prefix (default $FORECAST_ARTIFACT_BUCKET).")
    p.add_argument("--lock-path", type=Path, default=None, help="Single-flight lock file path.")
    p.add_argument("--run-id", default=None, help="Explicit run identifier.")
    p.add_argument("--resume-run-id", default=None, help="Resume an existing checkpointed run ID.")
    p.add_argument("--snapshot-out", type=Path, default=None, help="Optional path for models snapshot JSON.")
    p.add_argument("--previous-snapshot", type=Path, default=None, help="Optional prior snapshot JSON.")
    p.add_argument("--merge-leaderboard", action="store_true", help="Merge leaderboard/traces when snapshot window matches.")
    p.add_argument("--summary-md", type=Path, default=None, help="Optional path to append a Markdown run summary.")
    p.add_argument("--duckdb-memory-limit-mb", type=int, default=256, help="DuckDB memory cap in MiB.")
    p.add_argument("--duckdb-threads", type=int, default=1, help="DuckDB worker threads.")
    p.add_argument("--chunk-days", type=int, default=14, help="Chunk staging span in days.")
    p.add_argument("--no-publish-candidates", action="store_true", help="Skip updating candidates.json in GCS.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m backtesting",
        description="Run backtests, validate experiment specs, and inspect registries or artifacts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Execute a backtest from --spec or ad-hoc flags.")
    _add_run_spec_args(p_run)
    _add_run_runtime_args(p_run)
    p_val = sub.add_parser("validate-spec", help="Load & validate a JSON/YAML ExperimentSpec and print its SHA-256.")
    p_val.add_argument("path", type=Path, help="Path to a .json, .yaml, or .yml ExperimentSpec file.")
    p_val.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_list = sub.add_parser("list", help="List registered forecasters, Monte Carlo generators, and metrics.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_art = sub.add_parser("list-artifacts", help="List saved model manifests in LocalForecasterStore.")
    p_art.add_argument("--artifacts-dir", type=Path, default=None, help="Artifact store root.")
    p_art.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    add_sharded_subcommands(sub, _add_run_spec_args)
    return parser


def _run_validate_spec(args: argparse.Namespace, *, out: TextIO) -> int:
    spec = load_experiment_spec(args.path)
    digest = compute_spec_sha256(spec)
    if args.as_json:
        payload = {"name": spec.name, "mode": spec.mode.value, "models": len(spec.models), "series": len(spec.series), "sha256": digest}
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0
    out.write(f"Valid spec {spec.name} (mode={spec.mode.value}, models={len(spec.models)}, series={len(spec.series)})\n")
    out.write(f"sha256={digest}\n")
    return 0


def _write_registry_text(
    direct: list[dict[str, str]], trainable: list[dict[str, str]],
    generators: list[str], metrics: list[dict[str, object]], out: TextIO,
) -> None:
    out.write("Direct forecasters:\n")
    for item in direct or [{"name": "(none)", "version": ""}]:
        out.write(f"  {item['name']}" + (f" (v{item['version']})\n" if item["version"] else "\n"))
    out.write("Trainable forecasters:\n")
    for item in trainable or [{"name": "(none)", "version": ""}]:
        out.write(f"  {item['name']}" + (f" (v{item['version']})\n" if item["version"] else "\n"))
    out.write("Monte Carlo generators:\n")
    for name in generators or ["(none)"]:
        out.write(f"  {name}\n")
    out.write("Built-in metrics:\n")
    for m in metrics:
        out.write(f"  {m['name']} ({'lower_is_better' if m['lower_is_better'] else 'higher_is_better'})\n")


def _run_list(args: argparse.Namespace, deps: _CliDeps) -> int:
    direct = [{"name": s.name, "version": s.version, "compute_tier": s.compute_tier.value} for s in deps.forecaster_registry.specs]
    trainable = [{"name": s.name, "version": s.version, "compute_tier": s.compute_tier.value} for s in deps.forecaster_registry.trainable_specs]
    generators = list(deps.generator_registry.names)
    metrics = [{"name": n, "lower_is_better": deps.metric_registry.get(n).lower_is_better} for n in deps.metric_registry.names]
    if args.as_json:
        payload = {"direct_forecasters": direct, "trainable_forecasters": trainable, "generators": generators, "metrics": metrics}
        deps.out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0
    _write_registry_text(direct, trainable, generators, metrics, deps.out)
    return 0


def _run_list_artifacts(args: argparse.Namespace, deps: _CliDeps) -> int:
    artifacts_dir = _resolve_artifacts_dir(args.artifacts_dir, deps.env)
    if artifacts_dir is None:
        raise ValueError("--artifacts-dir is required (or set FORECAST_BACKTEST_DIR)")
    manifests = LocalForecasterStore(artifacts_dir, deps.forecaster_registry).list_manifests()
    if args.as_json:
        deps.out.write(json.dumps([m.to_dict() for m in manifests], indent=2, sort_keys=True) + "\n")
        return 0
    if not manifests:
        deps.out.write("(no artifacts)\n")
        return 0
    deps.out.write("ARTIFACT_ID\tMODEL\tSERIES\tHORIZON_S\tQ\tTRAINED_AS_OF_UTC\n")
    for m in manifests:
        deps.out.write(
            f"{m.artifact_id}\t{m.model_name}:v{m.model_version}\t{','.join(m.series_ids)}\t"
            f"{m.horizon_seconds}\t{m.target_quantile:g}\t{m.trained_as_of_utc}\n"
        )
    return 0


def _parse_utc_date(raw: str, flag: str) -> int:
    text = raw.strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"{flag} must be YYYY-MM-DD, got {raw!r}")
    try:
        day = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{flag} must be YYYY-MM-DD, got {raw!r}") from exc
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def _parse_series_token(raw: str) -> SeriesRef:
    token = raw.strip()
    sep = "/" if "/" in token else (":" if ":" in token else "")
    parts = token.split(sep, 2) if sep else []
    if len(parts) not in (2, 3) or any(not p.strip() for p in parts):
        raise ValueError(f"Invalid series ref {raw!r}; expected source/level[/key] or source:level[:key]")
    source, level = parts[0].strip(), parts[1].strip()
    if len(parts) == 2:
        return SeriesRef(source, level)
    third = parts[2].strip()
    if level == "fixed_cohort" and third.startswith("before:"):
        return SeriesRef(source, level, cohort_before_utc=int(third[7:]))
    return SeriesRef(source, level, key=third)


def _parse_series_arg(raw: str) -> tuple[SeriesRef, ...]:
    refs: list[SeriesRef] = []
    seen: set[str] = set()
    for part in raw.split(","):
        token = part.strip()
        items = tuple(t.series for t in CANONICAL_BENCHMARK_TARGETS) if token.lower() == "canonical" else (_parse_series_token(token),)
        for ref in items:
            if ref.canonical_id not in seen:
                seen.add(ref.canonical_id)
                refs.append(ref)
    return tuple(refs)


def _parse_model_token(
    raw: str, mode: RunMode, reg: ForecasterRegistry, store: LocalForecasterStore | None,
) -> ModelCandidateSpec:
    token = raw.strip()
    if not token:
        raise ValueError("Empty model entry in --models")
    if token.startswith("artifact:"):
        if store is None:
            raise ValueError(f"Artifact model {token!r} requires --artifacts-dir (or FORECAST_BACKTEST_DIR)")
        art_id = token.split(":", 1)[1].strip()
        manifest = store.get_manifest(art_id)
        return ModelCandidateSpec(alias=art_id[:63], name=manifest.model_name, kind=ModelKind.ARTIFACT, artifact_id=art_id)
    if mode is RunMode.TRAIN_AND_VERIFY and token in reg.trainable_names:
        return ModelCandidateSpec(alias=token, name=token, kind=ModelKind.TRAINABLE)
    if mode is RunMode.MONTE_CARLO and token in reg.trainable_names and token not in reg.names:
        return ModelCandidateSpec(alias=token, name=token, kind=ModelKind.TRAINABLE)
    if token in reg.names:
        return ModelCandidateSpec(alias=token, name=token, kind=ModelKind.DIRECT)
    if token in reg.trainable_names:
        return ModelCandidateSpec(alias=token, name=token, kind=ModelKind.TRAINABLE)
    raise ValueError(f"Unknown model {token!r}; direct={list(reg.names)}, trainable={list(reg.trainable_names)}")


def _expand_all_models(mode: RunMode, reg: ForecasterRegistry) -> tuple[ModelCandidateSpec, ...]:
    if mode is RunMode.TRAIN_AND_VERIFY:
        if not reg.trainable_names:
            raise ValueError("Cannot expand --models all: no trainable forecasters registered")
        return tuple(ModelCandidateSpec(alias=n, name=n, kind=ModelKind.TRAINABLE) for n in reg.trainable_names)
    if not reg.names:
        raise ValueError("Cannot expand --models all: no direct forecasters registered")
    return tuple(ModelCandidateSpec(alias=n, name=n, kind=ModelKind.DIRECT) for n in reg.names)


def _parse_model_tokens(
    raw_models: str, mode: RunMode, reg: ForecasterRegistry, store: LocalForecasterStore | None,
) -> tuple[ModelCandidateSpec, ...]:
    tokens = [t.strip() for t in raw_models.split(",")]
    if any(not t for t in tokens):
        raise ValueError("Empty model entry in --models")
    has_all = "all" in tokens
    specs: list[ModelCandidateSpec] = []
    seen: set[str] = set()
    for token in tokens:
        expanded = _expand_all_models(mode, reg) if token == "all" else (_parse_model_token(token, mode, reg, store),)
        for spec in expanded:
            if has_all and spec.alias in seen:
                continue
            seen.add(spec.alias)
            specs.append(spec)
    return tuple(specs)


def _build_adhoc_mc(mode: RunMode, mc_trials: int | None, start_utc: int, end_utc: int) -> MonteCarloSpec | None:
    if mode is not RunMode.MONTE_CARLO:
        if mc_trials is not None and mc_trials != 0:
            raise ValueError("--mc-trials > 0 requires --mode monte_carlo")
        return None
    trials = 20 if mc_trials is None else mc_trials
    if trials <= 0:
        raise ValueError("--mode monte_carlo requires --mc-trials > 0")
    return MonteCarloSpec(start_utc, end_utc, min(7 * 86400, end_utc - start_utc), trials=trials)


def _is_changed_models(raw_models: str | None) -> bool:
    if not raw_models:
        return False
    tokens = [t.strip() for t in raw_models.split(",")]
    if "changed" not in tokens:
        return False
    if len(tokens) != 1:
        raise ValueError("Cannot combine 'changed' with other entries in --models")
    return True


def _parse_horizons_arg(raw: str | int | None) -> tuple[int, ...]:
    if raw is None:
        return (CANONICAL_HORIZON_SECONDS,)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (parse_horizon_seconds(raw),)
    text = str(raw).strip().lower()
    if not text:
        return (CANONICAL_HORIZON_SECONDS,)
    if text == "all":
        return CANONICAL_HORIZON_SECONDS_TUPLE
    horizons: list[int] = []
    for tok in text.split(","):
        item = tok.strip()
        if not item:
            raise ValueError(f"Empty horizon entry in --horizon-seconds: {raw!r}")
        span = parse_horizon_seconds(item)
        if span in horizons:
            raise ValueError(f"Duplicate horizon in --horizon-seconds: {span}")
        horizons.append(span)
    return tuple(horizons)


def _default_train_days(max_horizon_seconds: int) -> int:
    if max_horizon_seconds <= HORIZON_1H_SECONDS:
        return 7
    if max_horizon_seconds <= HORIZON_1W_SECONDS:
        return 21
    return 45


def _default_window_days(max_horizon_seconds: int, train_days: int) -> int:
    if max_horizon_seconds <= HORIZON_1H_SECONDS:
        return max(30, train_days + 7)
    h_days = math.ceil(max_horizon_seconds / 86400)
    if max_horizon_seconds <= HORIZON_1W_SECONDS:
        return max(90, train_days + 2 * h_days + 62)
    return max(270, train_days + 2 * h_days + 185)


def _resolve_adhoc_window(
    args: argparse.Namespace, clock: Clock, train_days: int, pinned: tuple[int, int] | None, *,
    max_horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
) -> tuple[int, int]:
    if args.start_date is None and args.end_date is None and pinned is not None:
        return pinned
    now_day = clock.now_utc().date()
    default_end = int(datetime(now_day.year, now_day.month, now_day.day, tzinfo=timezone.utc).timestamp())
    end_utc = _parse_utc_date(args.end_date, "--end-date") if args.end_date else default_end
    span_days = _default_window_days(max_horizon_seconds, train_days)
    start_utc = _parse_utc_date(args.start_date, "--start-date") if args.start_date else end_utc - span_days * 86400
    return start_utc, end_utc


def _plan_if_incremental(
    args: argparse.Namespace, deps: _CliDeps, artifact_bucket: str | None, obj_store: ObjectStore | None,
) -> IncrementalPlan | None:
    if not _is_changed_models(args.models):
        if args.changed_since is not None:
            raise ValueError("--changed-since requires --models changed")
        return None
    if not args.series:
        raise ValueError("Ad-hoc run requires --models and --series (or pass --spec)")
    mode = RunMode(args.mode or "verify")
    series = _parse_series_arg(args.series)
    horizons = _parse_horizons_arg(args.horizon_seconds)
    if len(horizons) != 1:
        raise ValueError("--models changed requires a single --horizon-seconds value")
    quantile = CANONICAL_TARGET_QUANTILE if args.target_quantile is None else args.target_quantile
    cand_reg = GcsCandidateRegistryStore(obj_store, artifact_bucket).load() if artifact_bucket and obj_store else None
    repo_root = Path(__file__).resolve().parents[1] if args.repo_root is None else args.repo_root
    changed = collect_changed_files(repo_root, args.changed_since, run_cmd=deps.run_cmd) if args.changed_since else frozenset()
    return plan_incremental_run(
        mode, deps.forecaster_registry, cand_reg, series_ids=[s.canonical_id for s in series],
        horizon_seconds=horizons[0], target_quantile=quantile, changed_files=changed, repo_root=repo_root,
    )


def _build_adhoc_spec(
    args: argparse.Namespace, clock: Clock, reg: ForecasterRegistry, store: LocalForecasterStore | None, *,
    plan: IncrementalPlan | None = None,
) -> ExperimentSpec:
    if not args.models or not args.series:
        raise ValueError("Ad-hoc run requires --models and --series (or pass --spec)")
    mode = RunMode(args.mode or "verify")
    horizons = _parse_horizons_arg(args.horizon_seconds)
    max_h = max(horizons)
    default_train = _default_train_days(max_h)
    train_days = require_pos_int(default_train if args.initial_train_days is None else args.initial_train_days, "--initial-train-days")
    start_utc, end_utc = _resolve_adhoc_window(
        args, clock, train_days, None if plan is None else plan.pinned_window, max_horizon_seconds=max_h,
    )
    models = plan.model_specs if plan is not None else _parse_model_tokens(args.models, mode, reg, store)
    series = _parse_series_arg(args.series)
    quantile = CANONICAL_TARGET_QUANTILE if args.target_quantile is None else args.target_quantile
    stride = INTERVAL_SECONDS if args.stride_seconds is None else args.stride_seconds
    return ExperimentSpec(
        name=f"adhoc_{mode.value}", mode=mode, models=models, series=series,
        subset=HistorySubset(start_utc, end_utc),
        walk_forward=WalkForwardPolicy("expanding", train_days * 86400, origin_stride_seconds=stride),
        horizons_seconds=horizons, target_quantiles=(quantile,),
        monte_carlo=_build_adhoc_mc(mode, args.mc_trials, start_utc, end_utc),
        save_artifact_prefix=args.save_artifact_prefix,
    )


def _load_file_spec(args: argparse.Namespace) -> ExperimentSpec:
    conflicts = [f"--{k.replace('_', '-')}" for k in _AD_HOC_FLAGS if getattr(args, k) is not None]
    if conflicts:
        raise ValueError(f"Cannot combine --spec with ad-hoc flags: {', '.join(conflicts)}")
    return load_experiment_spec(args.spec)


def _resolve_run_id(args: argparse.Namespace, clock: Clock) -> tuple[str, bool]:
    if args.resume_run_id is not None:
        if args.run_id is not None and args.run_id != args.resume_run_id:
            raise ValueError("--run-id and --resume-run-id cannot differ")
        return str(args.resume_run_id), True
    if args.run_id is not None:
        return str(args.run_id), False
    return f"bt-{clock.now_utc().strftime('%Y%m%dT%H%M%SZ')}", False


def _resolve_data_dir(flag: Path | None, env: Mapping[str, str]) -> Path:
    if flag is not None:
        return flag
    raw = _env_str(env, "FORECAST_DATA_DIR")
    if raw is None:
        raise ValueError("--data-dir is required (or set FORECAST_DATA_DIR)")
    return Path(raw)


def _load_previous_snapshot(path: Path | None, snapshot_out: Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    if snapshot_out is None:
        raise ValueError("--previous-snapshot requires --snapshot-out")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Previous snapshot must be a JSON object: {path}")
    return parsed


def _summary_row(res: SeriesModelResult) -> dict[str, Any]:
    s = res.overall
    return {
        "model_alias": res.model_alias, "series_id": res.series.canonical_id,
        "horizon_seconds": res.horizon_seconds, "target_quantile": res.target_quantile,
        "mean_pinball_kw": s.mean_pinball_kw, "coverage_pct": s.coverage_pct,
        "exceedance_count": s.exceedance_count, "abstention_rate_pct": s.abstention_rate_pct,
        "saved_artifact_id": None if res.saved_artifact is None else res.saved_artifact.artifact_id,
        "gcs_uri": None if res.saved_artifact is None else res.saved_artifact.gcs_uri,
    }


def _write_run_text(
    result: BacktestRunResult, rows: list[dict[str, Any]], out_dir: Path, snapshot_out: Path | None,
    candidate_publish: CandidatePublishSummary | None, out: TextIO,
) -> None:
    out.write(f"Run {result.run_id} ({result.spec.mode.value}) · spec={result.spec.name} ({result.spec_sha256[:12]})\n")
    out.write("MODEL\tSERIES\tHORIZON_S\tQ\tPINBALL_KW\tCOV_PCT\tEXCEED\tABSTAIN_PCT\n")
    for r in rows:
        pb = "n/a" if r["mean_pinball_kw"] is None else f"{r['mean_pinball_kw']:.4f}"
        cov = "n/a" if r["coverage_pct"] is None else f"{r['coverage_pct']:.2f}"
        abst = "n/a" if r["abstention_rate_pct"] is None else f"{r['abstention_rate_pct']:.2f}"
        out.write(f"{r['model_alias']}\t{r['series_id']}\t{r['horizon_seconds']}\t{r['target_quantile']:g}\t{pb}\t{cov}\t{r['exceedance_count']}\t{abst}\n")
    out.write(f"out_dir={out_dir}\n")
    if snapshot_out is not None:
        out.write(f"snapshot={snapshot_out}\n")
    if candidate_publish is not None:
        if candidate_publish.skipped:
            out.write(f"candidates=skipped ({candidate_publish.skip_reason})\n")
        else:
            out.write(
                f"candidates=published {candidate_publish.published_count} "
                f"(total={candidate_publish.registry_size}) -> {candidate_publish.registry_uri}\n"
            )


def _append_summary_md(path: Path | None, markdown: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_sep = path.is_file() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8") as fh:
        if needs_sep:
            fh.write("\n")
        fh.write(markdown)


def _write_skipped_incremental(
    plan: IncrementalPlan, summary_md: Path | None, *, as_json: bool, out: TextIO,
) -> int:
    _append_summary_md(summary_md, format_incremental_skip_markdown(plan))
    if as_json:
        payload: dict[str, Any] = {
            "mode": plan.mode.value, "skipped": True, "skip_reason": "no_models_selected",
            "incremental": plan.to_dict(), "results": [],
        }
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0
    skipped = ",".join(plan.skipped_models) if plan.skipped_models else "(none)"
    out.write(f"Incremental backtest skipped (no models selected; mode={plan.mode.value}, skipped={skipped})\n")
    return 0


def _write_run_output(
    result: BacktestRunResult, out_dir: Path, snapshot_out: Path | None, *,
    candidate_publish: CandidatePublishSummary | None = None,
    plan: IncrementalPlan | None = None, as_json: bool, out: TextIO,
) -> None:
    rows = [_summary_row(r) for r in result.results]
    if as_json:
        payload = {
            "run_id": result.run_id, "spec_name": result.spec.name, "spec_sha256": result.spec_sha256,
            "mode": result.spec.mode.value, "started_utc": result.started_utc, "completed_utc": result.completed_utc,
            "out_dir": str(out_dir), "predictions_path": result.predictions_path,
            "snapshot_path": str(snapshot_out) if snapshot_out is not None else None,
            "candidate_publish": None if candidate_publish is None else candidate_publish.to_dict(),
            "incremental": None if plan is None else plan.to_dict(),
            "results": rows,
        }
        out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return
    _write_run_text(result, rows, out_dir, snapshot_out, candidate_publish, out)


def _publish_run_candidates(
    result: BacktestRunResult, artifact_bucket: str | None, *, no_publish: bool,
    forecaster_store: LocalForecasterStore | None, obj_store: ObjectStore | None, clock: Clock,
) -> CandidatePublishSummary | None:
    if artifact_bucket is None or no_publish:
        return None
    assert obj_store is not None
    return publish_candidates(
        result, GcsCandidateRegistryStore(obj_store, artifact_bucket), clock,
        artifact_bucket_uri=artifact_bucket, forecaster_store=forecaster_store, object_store=obj_store,
    )


def _resolve_runtime_deps(
    args: argparse.Namespace, deps: _CliDeps,
) -> tuple[Path, LocalForecasterStore | None, str | None, Path | None, ObjectStore | None]:
    if args.merge_leaderboard and args.snapshot_out is None:
        raise ValueError("--merge-leaderboard requires --snapshot-out")
    data_dir = _resolve_data_dir(args.data_dir, deps.env)
    artifacts_dir = _resolve_artifacts_dir(args.artifacts_dir, deps.env)
    artifact_bucket = args.artifact_bucket or _env_str(deps.env, "FORECAST_ARTIFACT_BUCKET")
    bt_dir = _env_str(deps.env, "FORECAST_BACKTEST_DIR")
    lock_path = args.lock_path if args.lock_path is not None else (Path(bt_dir) / "run.lock" if bt_dir is not None else None)
    forecaster_store = LocalForecasterStore(artifacts_dir, deps.forecaster_registry) if artifacts_dir is not None else None
    if artifact_bucket is not None and forecaster_store is None:
        raise ValueError("--artifact-bucket requires --artifacts-dir (or FORECAST_BACKTEST_DIR)")
    obj_store = (deps.object_store or GcsCliObjectStore()) if artifact_bucket is not None else None
    return data_dir, forecaster_store, artifact_bucket, lock_path, obj_store


def _finalize_run_outputs(
    args: argparse.Namespace, deps: _CliDeps, result: BacktestRunResult, *,
    prev_snapshot: Mapping[str, Any] | None, artifact_bucket: str | None,
    forecaster_store: LocalForecasterStore | None, obj_store: ObjectStore | None,
    plan: IncrementalPlan | None,
) -> None:
    if args.snapshot_out is not None:
        snap = build_models_snapshot(result, deps.clock, previous_snapshot=prev_snapshot, merge_leaderboard=args.merge_leaderboard)
        write_models_snapshot(snap, args.snapshot_out)
    pub = _publish_run_candidates(
        result, artifact_bucket, no_publish=args.no_publish_candidates,
        forecaster_store=forecaster_store, obj_store=obj_store, clock=deps.clock,
    )
    reasons = None if plan is None else {item.spec.alias: item.reasons for item in plan.selected}
    skipped = () if plan is None else plan.skipped_models
    _append_summary_md(args.summary_md, format_run_markdown(result, selected_reasons=reasons, skipped_models=skipped))
    _write_run_output(result, args.out_dir, args.snapshot_out, candidate_publish=pub, plan=plan, as_json=args.as_json, out=deps.out)


def _run_backtest(args: argparse.Namespace, deps: _CliDeps) -> int:
    data_dir, forecaster_store, artifact_bucket, lock_path, obj_store = _resolve_runtime_deps(args, deps)
    prev_snapshot = _load_previous_snapshot(args.previous_snapshot, args.snapshot_out)
    plan: IncrementalPlan | None = None
    if args.spec is not None:
        spec = _load_file_spec(args)
    else:
        plan = _plan_if_incremental(args, deps, artifact_bucket, obj_store)
        if plan is not None and plan.is_empty:
            return _write_skipped_incremental(plan, args.summary_md, as_json=args.as_json, out=deps.out)
        spec = _build_adhoc_spec(args, deps.clock, deps.forecaster_registry, forecaster_store, plan=plan)
    run_id, resume = _resolve_run_id(args, deps.clock)
    cfg = StagingConfig(require_pos_int(args.chunk_days, "--chunk-days") * 86400, args.duckdb_threads, args.duckdb_memory_limit_mb)
    loader = open_bounded_duckdb_loader(data_dir, config=cfg)
    with SqliteCheckpointStore(args.out_dir / "checkpoints.sqlite") as cp_store:
        runner = BacktestRunner(
            loader, forecaster_registry=deps.forecaster_registry, generator_registry=deps.generator_registry,
            metric_registry=deps.metric_registry, forecaster_store=forecaster_store, checkpoint_store=cp_store,
            object_store=obj_store, artifact_bucket_uri=artifact_bucket, staging_config=cfg, clock=deps.clock,
        )
        result = runner.run(spec, run_id=run_id, out_dir=args.out_dir, lock_path=lock_path, resume=resume)
    _finalize_run_outputs(
        args, deps, result, prev_snapshot=prev_snapshot, artifact_bucket=artifact_bucket,
        forecaster_store=forecaster_store, obj_store=obj_store, plan=plan,
    )
    return 0


def _sharded_helpers() -> dict[str, Any]:
    return {
        "env_str": _env_str,
        "resolve_data_dir": _resolve_data_dir,
        "resolve_artifacts_dir": _resolve_artifacts_dir,
        "resolve_run_id": _resolve_run_id,
        "load_previous_snapshot": _load_previous_snapshot,
        "load_file_spec": _load_file_spec,
        "plan_if_incremental": _plan_if_incremental,
        "build_adhoc_spec": _build_adhoc_spec,
        "parse_horizons_arg": _parse_horizons_arg,
    }


def _dispatch(args: argparse.Namespace, deps: _CliDeps) -> int:
    if args.command == "run":
        return _run_backtest(args, deps)
    if args.command == "prepare-shards":
        return run_prepare_shards(args, deps, _sharded_helpers())
    if args.command == "run-shard":
        return run_single_shard(args, deps)
    if args.command == "merge-shards":
        return run_merge_shards(args, deps, _sharded_helpers())
    if args.command == "validate-spec":
        return _run_validate_spec(args, out=deps.out)
    if args.command == "list":
        return _run_list(args, deps)
    return _run_list_artifacts(args, deps)


def main(
    argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None,
    clock: Clock | None = None, forecaster_registry: ForecasterRegistry | None = None,
    generator_registry: SyntheticGeneratorRegistry | None = None, metric_registry: MetricRegistry | None = None,
    object_store: ObjectStore | None = None, run_cmd: RunCommand | None = None,
    stream: TextIO | None = None, err_stream: TextIO | None = None,
) -> int:
    args = _build_parser().parse_args(argv)
    err = err_stream if err_stream is not None else sys.stderr
    deps = _CliDeps(
        os.environ if env is None else env,
        clock if clock is not None else SystemClock(),
        forecaster_registry if forecaster_registry is not None else default_registry(),
        generator_registry if generator_registry is not None else default_generator_registry(),
        metric_registry if metric_registry is not None else default_metric_registry(),
        object_store,
        subprocess.run if run_cmd is None else run_cmd,
        stream if stream is not None else sys.stdout,
    )
    try:
        return _dispatch(args, deps)
    except BacktestLockError as exc:
        err.write(f"Lock contention: {exc}\n")
        return 1
    except (CheckpointMismatchError, ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        err.write(f"Error: {format_cli_error(exc)}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
