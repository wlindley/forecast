"""Thin CLI entrypoint for active-forecaster schedule, live runner, backfill, and snapshots.

User docs:
    Run `python3 -m forecasting <subcommand> ...` (or `python3 -m forecasting.cli ...`):
    - `status [--data-dir PATH] [--json]`
    - `switch --model NAME [--version VER] [--forecaster-id ID] [--params-json '{}']
      [--artifact-id ID] --effective-from <iso-with-offset|now> [--reason TEXT]`
    - `backfill [--days 30] [--bootstrap]`
    - `run [--bootstrap-days 30] [--lookback-minutes 60] [--snapshot-out PATH]`
    - `snapshot [--days 30] [--out PATH]`
    - `promote [--artifact-bucket GS_URI] [--dry-run] [--effective-from ISO|now]
      [--max-abstention-pct 5.0] [--min-improvement-pct 1.0] [--min-evaluated-slots 288]
      [--max-age-days 30] [--json]`

Maintainer docs:
    Top of the `forecasting` DAG; never imported by `forecasting/__init__.py`.
    Accepts `clock`, `registry`, `context_loader`, `artifact_store`,
    `object_store`, `candidate_store`, `env`, `stdout`, and `stderr` overrides
    on `main(...)` so CLI boundary tests run deterministically with fakes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TextIO

from forecast_common.clock import Clock, SystemClock, parse_iso_utc
from forecast_common.files import atomic_write_text
from forecast_common.subprocess_util import format_cli_error
from forecast_data import (
    DuckDbParquetStore,
    GcsCliObjectStore,
    ObjectStore,
    align_5m_floor,
    default_source_specs,
    to_epoch_utc,
    validate_5m_timestamp,
)
from forecasting.artifact_store import LocalForecasterStore
from forecasting.base import ContextLoader, ForecasterStore
from forecasting.boundaries import (
    ActiveForecasterEntry,
    CandidateRegistryStore,
    ParamValue,
    derive_artifact_bucket_uri,
    validate_gcs_uri,
)
from forecasting.candidate_store import GcsCandidateRegistryStore
from forecasting.canonical import ScheduleRuleError
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.forecast_log import SqliteForecastLogStore
from forecasting.promotion import PromotionPolicy, promote_best_forecaster
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.runner import ActiveForecasterService, ForecasterResolver, switch_active_forecaster
from forecasting.schedule_store import SqliteForecasterScheduleStore
from forecasting.snapshot import ACTIVE_MODEL_SECTION_ID, build_active_model_snapshot
from forecasting.sqlite_schema import ForecastingSchemaError

DEFAULT_DATA_DIR = "/var/lib/forecast-data"


@dataclass(frozen=True)
class _CliDeps:
    data_dir: pathlib.Path
    registry: ForecasterRegistry
    artifact_store: ForecasterStore
    loader: ContextLoader | None
    object_store: ObjectStore | None
    candidate_store: CandidateRegistryStore | None
    clock: Clock
    env: Mapping[str, str]
    out: TextIO


def _add_data_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default=argparse.SUPPRESS, help="Data directory (default: $FORECAST_DATA_DIR)")


def _add_promote_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    pr = sub.add_parser("promote", help="Promote the best verified GCS candidate forecaster to active")
    _add_data_dir_arg(pr)
    pr.add_argument("--artifact-bucket", default=None, help="GCS artifact bucket URI (defaults to env)")
    pr.add_argument("--dry-run", action="store_true", help="Evaluate candidates without syncing or mutating schedule")
    pr.add_argument("--effective-from", default=None, help="Optional explicit ISO-8601 timestamp or 'now'")
    pr.add_argument("--max-abstention-pct", type=float, default=5.0, help="Max allowed abstention %% per series")
    pr.add_argument("--min-improvement-pct", type=float, default=1.0, help="Min relative %% gain over active")
    pr.add_argument("--min-evaluated-slots", type=int, default=288, help="Min evaluated 5m slots per series")
    pr.add_argument("--max-age-days", type=int, default=30, help="Max candidate age in days (0 disables)")
    pr.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")


def _add_switch_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sw = sub.add_parser("switch", help="Append a Pacific-weekend active-forecaster transition")
    _add_data_dir_arg(sw)
    sw.add_argument("--model", required=True, help="Registered model name")
    sw.add_argument("--version", default=None, help="Model version (defaults to registry/artifact version)")
    sw.add_argument("--forecaster-id", default=None, help="Display ID (defaults to '<model>@<version>')")
    sw.add_argument("--params-json", default="{}", help="JSON object of model constructor params")
    sw.add_argument("--artifact-id", default=None, help="Optional ForecasterStore artifact ID")
    sw.add_argument("--effective-from", required=True, help="ISO-8601 timestamp with offset, or 'now'")
    sw.add_argument("--reason", default="", help="Optional transition note")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecasting", description="Active forecaster timeline, runner, and snapshots")
    parser.add_argument("--data-dir", default=None, help="Data directory (default: $FORECAST_DATA_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="Show active forecaster and schedule timeline")
    _add_data_dir_arg(st)
    st.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    _add_switch_subparser(sub)
    bf = sub.add_parser("backfill", help="Run idempotent leak-free historical backfill")
    _add_data_dir_arg(bf)
    bf.add_argument("--days", type=int, default=30)
    bf.add_argument("--bootstrap", action="store_true")
    rn = sub.add_parser("run", help="Bootstrap/backfill if needed, issue due forecasts, and write snapshot")
    _add_data_dir_arg(rn)
    rn.add_argument("--bootstrap-days", type=int, default=30)
    rn.add_argument("--lookback-minutes", type=int, default=60)
    rn.add_argument("--snapshot-out", type=pathlib.Path, default=None)
    sn = sub.add_parser("snapshot", help="Build active_model status snapshot JSON")
    _add_data_dir_arg(sn)
    sn.add_argument("--days", type=int, default=30)
    sn.add_argument("--out", type=pathlib.Path, default=None)
    _add_promote_subparser(sub)
    return parser


def _parse_params_json(raw: str) -> tuple[tuple[str, ParamValue], ...]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--params-json must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"--params-json must be a JSON object, got {type(parsed).__name__}")
    return tuple((str(k), v) for k, v in parsed.items())


def _parse_effective_from(raw: str, clock: Clock) -> int:
    if raw.strip().lower() == "now":
        return align_5m_floor(to_epoch_utc(clock.now_utc()))
    return validate_5m_timestamp(to_epoch_utc(parse_iso_utc(raw, "effective_from")))


def _default_loader(data_dir: pathlib.Path) -> ContextLoader:
    return DuckDbContextLoader(DuckDbParquetStore(data_dir), default_source_specs())


def _cmd_status(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    clock: Clock, out: TextIO,
) -> int:
    as_of_utc = align_5m_floor(to_epoch_utc(clock.now_utc()))
    active = sched.active_at(as_of_utc)
    entries = sched.list_entries()
    latest_origin = flog.latest_origin_utc()
    if args.as_json:
        payload = {
            "asOfUtc": as_of_utc, "activeForecaster": None if active is None else active.to_dict(),
            "latestOriginUtc": latest_origin, "timeline": [e.to_dict() for e in entries],
        }
        out.write(json.dumps(payload, indent=2) + "\n")
        return 0
    active_desc = "none" if active is None else f"{active.forecaster_id} (since {active.effective_from_pacific})"
    out.write(f"Active forecaster: {active_desc}\n")
    out.write(f"Latest issued origin UTC: {latest_origin}\n")
    out.write(f"Timeline entries: {len(entries)}\n")
    return 0


def _cmd_switch(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    registry: ForecasterRegistry, art_store: ForecasterStore, clock: Clock, out: TextIO,
) -> int:
    effective_utc = _parse_effective_from(args.effective_from, clock)
    params = _parse_params_json(args.params_json)
    if args.version is not None:
        version = args.version
    elif args.artifact_id is not None:
        version = art_store.get_manifest(args.artifact_id).model_version
    else:
        version = registry.get_spec(args.model).version
    entry = ActiveForecasterEntry(
        effective_from_utc=effective_utc, forecaster_id=args.forecaster_id or f"{args.model}@{version}",
        model_name=args.model, model_version=version, params=params, artifact_id=args.artifact_id,
        recorded_at_utc=to_epoch_utc(clock.now_utc()), reason=args.reason,
    )
    appended = switch_active_forecaster(sched, flog, ForecasterResolver(registry, art_store), entry)
    out.write(json.dumps({"command": "switch", "entry": appended.to_dict()}, indent=2) + "\n")
    return 0


def _cmd_run(
    args: argparse.Namespace, data_dir: pathlib.Path, svc: ActiveForecasterService,
    sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, loader: ContextLoader,
    clock: Clock, out: TextIO,
) -> int:
    boot = svc.ensure_bootstrapped(bootstrap_days=args.bootstrap_days) if args.bootstrap_days > 0 else None
    if args.bootstrap_days > 0 and (boot is not None or flog.latest_origin_utc() is None):
        summary = replace(svc.backfill(days=args.bootstrap_days, bootstrap=False), bootstrapped_entry=boot)
    else:
        summary = svc.issue_due_forecasts(lookback_minutes=args.lookback_minutes)
    snap = build_active_model_snapshot(sched, flog, loader, clock, window_days=30)
    snap_path = args.snapshot_out or (data_dir / "snapshots" / ACTIVE_MODEL_SECTION_ID / "latest.json")
    atomic_write_text(snap_path, json.dumps(snap, indent=2) + "\n")
    out.write(json.dumps({
        "command": "run", "issue": summary.to_dict(), "snapshotPath": str(snap_path), "snapshotStatus": snap["status"],
    }, indent=2) + "\n")
    return 0


def _cmd_snapshot(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    loader: ContextLoader, clock: Clock, out: TextIO,
) -> int:
    snap = build_active_model_snapshot(sched, flog, loader, clock, window_days=args.days)
    rendered = json.dumps(snap, indent=2) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
        out.write(json.dumps({"command": "snapshot", "out": str(args.out), "status": snap["status"]}, indent=2) + "\n")
    else:
        out.write(rendered)
    return 0


def _resolve_artifact_bucket(flag: str | None, env: Mapping[str, str]) -> str:
    if flag and flag.strip():
        return validate_gcs_uri(flag.strip(), "artifact_bucket")
    explicit = env.get("FORECAST_ARTIFACT_BUCKET", "").strip()
    if explicit:
        return validate_gcs_uri(explicit, "FORECAST_ARTIFACT_BUCKET")
    backup = env.get("FORECAST_BACKUP_BUCKET", "").strip()
    if backup:
        return derive_artifact_bucket_uri(backup)
    raise ValueError("Artifact bucket URI required via --artifact-bucket, FORECAST_ARTIFACT_BUCKET, or FORECAST_BACKUP_BUCKET")


def _build_promotion_policy(args: argparse.Namespace) -> PromotionPolicy:
    if args.max_age_days < 0:
        raise ValueError(f"--max-age-days must be >= 0, got {args.max_age_days!r}")
    return PromotionPolicy(
        max_abstention_rate_pct=args.max_abstention_pct,
        min_evaluated_slots=args.min_evaluated_slots,
        min_relative_improvement=args.min_improvement_pct / 100.0,
        max_candidate_age_seconds=None if args.max_age_days == 0 else args.max_age_days * 86400,
    )


def _cmd_promote(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, deps: _CliDeps,
) -> int:
    policy = _build_promotion_policy(args)
    effective_utc = None if args.effective_from is None else _parse_effective_from(args.effective_from, deps.clock)
    bucket_uri: str | None = None
    obj_store = deps.object_store or GcsCliObjectStore()
    c_store = deps.candidate_store
    if c_store is None:
        bucket_uri = _resolve_artifact_bucket(args.artifact_bucket, deps.env)
        c_store = GcsCandidateRegistryStore(obj_store, bucket_uri)
    decision = promote_best_forecaster(
        c_store, sched, flog, deps.registry, deps.artifact_store, deps.clock,
        policy=policy, object_store=obj_store, artifact_bucket_uri=bucket_uri,
        effective_from_utc=effective_utc, dry_run=args.dry_run,
    )
    payload = {"command": "promote", "dryRun": args.dry_run, "artifactBucket": bucket_uri, **decision.to_dict()}
    deps.out.write(json.dumps(payload, indent=2) + "\n")
    return 0


def _dispatch(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, deps: _CliDeps,
) -> int:
    if args.command == "status":
        return _cmd_status(args, sched, flog, deps.clock, deps.out)
    if args.command == "switch":
        return _cmd_switch(args, sched, flog, deps.registry, deps.artifact_store, deps.clock, deps.out)
    if args.command == "promote":
        return _cmd_promote(args, sched, flog, deps)
    active_loader = deps.loader if deps.loader is not None else _default_loader(deps.data_dir)
    if args.command == "snapshot":
        return _cmd_snapshot(args, sched, flog, active_loader, deps.clock, deps.out)
    svc = ActiveForecasterService(sched, flog, active_loader, ForecasterResolver(deps.registry, deps.artifact_store), deps.clock)
    if args.command == "backfill":
        res = svc.backfill(days=args.days, bootstrap=args.bootstrap)
        deps.out.write(json.dumps({"command": "backfill", "result": res.to_dict()}, indent=2) + "\n")
        return 0
    return _cmd_run(args, deps.data_dir, svc, sched, flog, active_loader, deps.clock, deps.out)


_CLI_ERRORS = (
    ScheduleRuleError, ForecastingSchemaError, KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError,
)


def main(
    argv: Sequence[str] | None = None, *, clock: Clock | None = None, registry: ForecasterRegistry | None = None,
    context_loader: ContextLoader | None = None, artifact_store: ForecasterStore | None = None,
    object_store: ObjectStore | None = None, candidate_store: CandidateRegistryStore | None = None,
    env: Mapping[str, str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None,
) -> int:
    """Parse CLI args, open `forecasting.sqlite`, dispatch subcommand, and return exit code."""
    out, err = stdout or sys.stdout, stderr or sys.stderr
    active_env = os.environ if env is None else env
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    data_dir = pathlib.Path(getattr(args, "data_dir", None) or active_env.get("FORECAST_DATA_DIR", DEFAULT_DATA_DIR))
    active_reg = registry or default_registry()
    deps = _CliDeps(
        data_dir, active_reg, artifact_store or LocalForecasterStore(data_dir / "models", active_reg),
        context_loader, object_store, candidate_store, clock or SystemClock(), active_env, out,
    )
    db_path = data_dir / "forecasting.sqlite"
    try:
        with SqliteForecasterScheduleStore(db_path) as sched, SqliteForecastLogStore(db_path) as flog:
            return _dispatch(args, sched, flog, deps)
    except _CLI_ERRORS as exc:
        err.write(f"error: {format_cli_error(exc)}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
