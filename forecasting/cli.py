from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from forecasting._horizon_cli import run_all_horizons, run_horizon_inproc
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
from forecasting.canonical import (
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_HORIZON_SECONDS_TUPLE,
    ScheduleRuleError,
    format_horizon_slug,
    parse_horizon_seconds,
)
from forecasting.data_adapter import DuckDbContextLoader
from forecasting.forecast_log import SqliteForecastLogStore
from forecasting.promotion import PromotionPolicy, default_promotion_policy, promote_best_forecaster
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.runner import ActiveForecasterService, ForecasterResolver, switch_active_forecaster
from forecasting.schedule_store import SqliteForecasterScheduleStore
from forecasting.snapshot import build_active_model_snapshot
from forecasting.sqlite_schema import (
    FORECASTING_SCHEMA_V1,
    ForecastingSchemaError,
    migrate_forecasting_db,
)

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
    isolated_subprocesses: bool = False


def _add_data_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default=argparse.SUPPRESS, help="Data directory (default: $FORECAST_DATA_DIR)")


def _add_horizon_arg(parser: argparse.ArgumentParser, *, default: str | None, help_text: str) -> None:
    parser.add_argument("--horizon", default=default, help=help_text)


def _add_promote_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    pr = sub.add_parser("promote", help="Promote the best verified GCS candidate forecaster to active")
    _add_data_dir_arg(pr)
    _add_horizon_arg(pr, default=None, help_text="Horizon (1h, 1w, 1m, seconds, or 'all')")
    pr.add_argument("--artifact-bucket", default=None, help="GCS artifact bucket URI (defaults to env)")
    pr.add_argument("--dry-run", action="store_true", help="Evaluate candidates without syncing or mutating schedule")
    pr.add_argument("--effective-from", default=None, help="Optional explicit ISO-8601 timestamp or 'now'")
    pr.add_argument("--max-abstention-pct", type=float, default=None, help="Max allowed abstention %% per series")
    pr.add_argument("--min-improvement-pct", type=float, default=None, help="Min relative %% gain over active")
    pr.add_argument("--min-evaluated-slots", type=int, default=None, help="Min evaluated 5m slots per series")
    pr.add_argument("--max-age-days", type=int, default=None, help="Max candidate age in days (0 disables)")
    pr.add_argument("--cooldown-days", type=int, default=None, help="Min days between switches (0 disables)")
    pr.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")


def _add_switch_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sw = sub.add_parser("switch", help="Append a Pacific-weekend active-forecaster transition")
    _add_data_dir_arg(sw)
    _add_horizon_arg(sw, default="1h", help_text="Target horizon (1h, 1w, 1m, or seconds; default: 1h)")
    sw.add_argument("--model", required=True, help="Registered model name")
    sw.add_argument("--version", default=None, help="Model version (defaults to registry/artifact version)")
    sw.add_argument("--forecaster-id", default=None, help="Display ID (defaults to '<model>@<version>')")
    sw.add_argument("--params-json", default="{}", help="JSON object of model constructor params")
    sw.add_argument("--artifact-id", default=None, help="Optional ForecasterStore artifact ID")
    sw.add_argument("--effective-from", required=True, help="ISO-8601 timestamp with offset, or 'now'")
    sw.add_argument("--reason", default="", help="Optional transition note")


def _add_run_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    rn = sub.add_parser("run", help="Bootstrap/backfill if needed, issue due forecasts, and write snapshot")
    _add_data_dir_arg(rn)
    _add_horizon_arg(rn, default=None, help_text="Horizon (1h, 1w, 1m, seconds, or 'all')")
    rn.add_argument("--bootstrap-days", type=int, default=30)
    rn.add_argument("--lookback-minutes", type=int, default=60)
    rn.add_argument("--snapshot-out", type=pathlib.Path, default=None)
    rn.add_argument("--result-out", type=pathlib.Path, default=None, help=argparse.SUPPRESS)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecasting", description="Active forecaster timeline, runner, and snapshots")
    parser.add_argument("--data-dir", default=None, help="Data directory (default: $FORECAST_DATA_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="Show active forecaster and schedule timeline")
    _add_data_dir_arg(st)
    _add_horizon_arg(st, default=None, help_text="Horizon (1h, 1w, 1m, seconds, or 'all')")
    st.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    _add_switch_subparser(sub)
    bf = sub.add_parser("backfill", help="Run idempotent leak-free historical backfill")
    _add_data_dir_arg(bf)
    _add_horizon_arg(bf, default="1h", help_text="Target horizon (1h, 1w, 1m, or seconds; default: 1h)")
    bf.add_argument("--days", type=int, default=30)
    bf.add_argument("--bootstrap", action="store_true")
    _add_run_subparser(sub)
    sn = sub.add_parser("snapshot", help="Build active_model status snapshot JSON")
    _add_data_dir_arg(sn)
    _add_horizon_arg(sn, default="1h", help_text="Target horizon (1h, 1w, 1m, or seconds; default: 1h)")
    sn.add_argument("--days", type=int, default=30)
    sn.add_argument("--out", type=pathlib.Path, default=None)
    mg = sub.add_parser("migrate", help="Migrate forecasting.sqlite to the latest schema version with backup")
    _add_data_dir_arg(mg)
    mg.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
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


def _parse_horizon_selection(raw: str | None) -> int | None:
    if raw is None or raw.strip().lower() == "all":
        return None
    return parse_horizon_seconds(raw)


def _default_loader(data_dir: pathlib.Path) -> ContextLoader:
    return DuckDbContextLoader(DuckDbParquetStore(data_dir), default_source_specs())


def _status_for_horizon(
    sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, as_of_utc: int, horizon_seconds: int
) -> dict[str, object]:
    active = sched.active_at(as_of_utc, horizon_seconds=horizon_seconds)
    entries = sched.list_entries(horizon_seconds=horizon_seconds)
    latest_origin = flog.latest_origin_utc(horizon_seconds=horizon_seconds)
    return {
        "horizonSeconds": horizon_seconds,
        "activeForecaster": None if active is None else active.to_dict(),
        "latestOriginUtc": latest_origin,
        "timeline": [e.to_dict() for e in entries],
    }


def _render_status_text(
    sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, as_of_utc: int, selected: int | None, out: TextIO
) -> None:
    primary_h = CANONICAL_HORIZON_SECONDS if selected is None else selected
    active = sched.active_at(as_of_utc, horizon_seconds=primary_h)
    entries = sched.list_entries(horizon_seconds=primary_h)
    latest_origin = flog.latest_origin_utc(horizon_seconds=primary_h)
    active_desc = "none" if active is None else f"{active.forecaster_id} (since {active.effective_from_pacific})"
    out.write(f"Active forecaster: {active_desc}\n")
    out.write(f"Latest issued origin UTC: {latest_origin}\n")
    out.write(f"Timeline entries: {len(entries)}\n")
    if selected is None and sched.schema_version > FORECASTING_SCHEMA_V1:
        for h in CANONICAL_HORIZON_SECONDS_TUPLE[1:]:
            act_h = sched.active_at(as_of_utc, horizon_seconds=h)
            ent_h = sched.list_entries(horizon_seconds=h)
            lat_h = flog.latest_origin_utc(horizon_seconds=h)
            if act_h is not None or ent_h or lat_h is not None:
                desc_h = "none" if act_h is None else act_h.forecaster_id
                out.write(f"[{format_horizon_slug(h)}] active={desc_h} latest_origin={lat_h} entries={len(ent_h)}\n")


def _cmd_status(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    clock: Clock, out: TextIO,
) -> int:
    as_of_utc = align_5m_floor(to_epoch_utc(clock.now_utc()))
    selected = _parse_horizon_selection(args.horizon)
    if not args.as_json:
        _render_status_text(sched, flog, as_of_utc, selected, out)
        return 0
    if selected is not None:
        payload = {"asOfUtc": as_of_utc, "schemaVersion": sched.schema_version, **_status_for_horizon(sched, flog, as_of_utc, selected)}
    else:
        by_h = {format_horizon_slug(h): _status_for_horizon(sched, flog, as_of_utc, h) for h in CANONICAL_HORIZON_SECONDS_TUPLE}
        primary = by_h[format_horizon_slug(CANONICAL_HORIZON_SECONDS)]
        payload = {
            "asOfUtc": as_of_utc, "schemaVersion": sched.schema_version,
            "activeForecaster": primary["activeForecaster"], "latestOriginUtc": primary["latestOriginUtc"],
            "timeline": primary["timeline"], "horizons": by_h,
        }
    out.write(json.dumps(payload, indent=2) + "\n")
    return 0


def _cmd_switch(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    registry: ForecasterRegistry, art_store: ForecasterStore, clock: Clock, out: TextIO,
) -> int:
    horizon = parse_horizon_seconds(args.horizon)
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
        recorded_at_utc=to_epoch_utc(clock.now_utc()), reason=args.reason, horizon_seconds=horizon,
    )
    appended = switch_active_forecaster(sched, flog, ForecasterResolver(registry, art_store), entry)
    out.write(json.dumps({"command": "switch", "horizonSeconds": horizon, "entry": appended.to_dict()}, indent=2) + "\n")
    return 0


def _cmd_snapshot(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    loader: ContextLoader, clock: Clock, out: TextIO,
) -> int:
    horizon = parse_horizon_seconds(args.horizon)
    snap = build_active_model_snapshot(sched, flog, loader, clock, horizon_seconds=horizon, window_days=args.days)
    rendered = json.dumps(snap, separators=(",", ":")) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, rendered)
        out.write(json.dumps({"command": "snapshot", "horizonSeconds": horizon, "out": str(args.out), "status": snap["status"]}, indent=2) + "\n")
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


def _build_promotion_policy(args: argparse.Namespace, horizon_seconds: int) -> PromotionPolicy:
    base = default_promotion_policy(horizon_seconds)
    max_age = base.max_candidate_age_seconds
    if args.max_age_days is not None:
        if args.max_age_days < 0:
            raise ValueError(f"--max-age-days must be >= 0, got {args.max_age_days!r}")
        max_age = None if args.max_age_days == 0 else args.max_age_days * 86400
    cooldown = base.switch_cooldown_seconds
    if args.cooldown_days is not None:
        if args.cooldown_days < 0:
            raise ValueError(f"--cooldown-days must be >= 0, got {args.cooldown_days!r}")
        cooldown = args.cooldown_days * 86400
    return PromotionPolicy(
        targets=base.targets, horizon_seconds=base.horizon_seconds, target_quantile=base.target_quantile,
        max_abstention_rate_pct=base.max_abstention_rate_pct if args.max_abstention_pct is None else args.max_abstention_pct,
        min_evaluated_slots=base.min_evaluated_slots if args.min_evaluated_slots is None else args.min_evaluated_slots,
        min_relative_improvement=base.min_relative_improvement if args.min_improvement_pct is None else args.min_improvement_pct / 100.0,
        max_candidate_age_seconds=max_age, switch_cooldown_seconds=cooldown,
    )


def _promote_one(
    args: argparse.Namespace, horizon: int, c_store: CandidateRegistryStore, obj_store: ObjectStore,
    bucket_uri: str | None, effective_utc: int | None, sched: SqliteForecasterScheduleStore,
    flog: SqliteForecastLogStore, deps: _CliDeps,
) -> dict[str, object]:
    decision = promote_best_forecaster(
        c_store, sched, flog, deps.registry, deps.artifact_store, deps.clock,
        policy=_build_promotion_policy(args, horizon), object_store=obj_store,
        artifact_bucket_uri=bucket_uri, effective_from_utc=effective_utc, dry_run=args.dry_run,
    )
    return {"horizonSeconds": horizon, **decision.to_dict()}


def _cmd_promote(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore, deps: _CliDeps,
) -> int:
    selected = _parse_horizon_selection(args.horizon)
    effective_utc = None if args.effective_from is None else _parse_effective_from(args.effective_from, deps.clock)
    obj_store = deps.object_store or GcsCliObjectStore()
    bucket_uri = None if deps.candidate_store is not None else _resolve_artifact_bucket(args.artifact_bucket, deps.env)
    c_store = deps.candidate_store or GcsCandidateRegistryStore(obj_store, bucket_uri or "")
    if selected is not None:
        one = _promote_one(args, selected, c_store, obj_store, bucket_uri, effective_utc, sched, flog, deps)
        deps.out.write(json.dumps({"command": "promote", "dryRun": args.dry_run, "artifactBucket": bucket_uri, **one}, indent=2) + "\n")
        return 0
    by_h: dict[str, dict[str, object]] = {}
    for h in CANONICAL_HORIZON_SECONDS_TUPLE:
        slug = format_horizon_slug(h)
        if sched.schema_version == FORECASTING_SCHEMA_V1 and h != CANONICAL_HORIZON_SECONDS:
            by_h[slug] = {"horizonSeconds": h, "skipped": "schema_v1"}
        else:
            by_h[slug] = _promote_one(args, h, c_store, obj_store, bucket_uri, effective_utc, sched, flog, deps)
    primary = by_h[format_horizon_slug(CANONICAL_HORIZON_SECONDS)]
    deps.out.write(json.dumps({"command": "promote", "dryRun": args.dry_run, "artifactBucket": bucket_uri, **primary, "horizons": by_h}, indent=2) + "\n")
    return 0


def _cmd_backfill(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    loader: ContextLoader, deps: _CliDeps,
) -> int:
    horizon = parse_horizon_seconds(args.horizon)
    svc = ActiveForecasterService(
        sched, flog, loader, ForecasterResolver(deps.registry, deps.artifact_store), deps.clock, horizon_seconds=horizon,
    )
    res = svc.backfill(days=args.days, bootstrap=args.bootstrap)
    deps.out.write(json.dumps({"command": "backfill", "horizonSeconds": horizon, "result": res.to_dict()}, indent=2) + "\n")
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
    if args.command == "backfill":
        return _cmd_backfill(args, sched, flog, active_loader, deps)
    selected = _parse_horizon_selection(args.horizon)
    if selected is None:
        return run_all_horizons(
            args, schema_version=sched.schema_version, isolated=deps.isolated_subprocesses, data_dir=deps.data_dir,
            env=deps.env, out=deps.out, sched=sched, flog=flog, loader=active_loader,
            registry=deps.registry, artifact_store=deps.artifact_store, clock=deps.clock,
        )
    res_one = run_horizon_inproc(
        args, selected, data_dir=deps.data_dir, sched=sched, flog=flog,
        loader=active_loader, registry=deps.registry, artifact_store=deps.artifact_store, clock=deps.clock,
    )
    rendered = json.dumps(res_one, indent=2) + "\n"
    if getattr(args, "result_out", None) is not None:
        atomic_write_text(args.result_out, rendered)
    deps.out.write(rendered)
    return 0


_CLI_ERRORS = (
    ScheduleRuleError, ForecastingSchemaError, KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError,
)


def _cmd_migrate(args: argparse.Namespace, db_path: pathlib.Path, out: TextIO) -> int:
    result = migrate_forecasting_db(db_path)
    if args.as_json:
        out.write(json.dumps({"command": "migrate", **result.to_dict()}, indent=2) + "\n")
        return 0
    if result.already_current:
        out.write(f"Schema at {result.db_path} is already v{result.to_version}.\n")
    else:
        out.write(
            f"Migrated {result.db_path} v{result.from_version}->v{result.to_version} "
            f"({result.migrated_schedule_rows} schedule rows; backup: {result.backup_path}).\n"
        )
    return 0


def _resolve_cli_registry(
    args: argparse.Namespace, sched: SqliteForecasterScheduleStore, injected: ForecasterRegistry | None,
) -> ForecasterRegistry:
    if injected is not None:
        return injected
    if args.command in ("status", "snapshot"):
        return default_registry(model_names=())
    if args.command == "run":
        selected = _parse_horizon_selection(args.horizon)
        if selected is not None:
            needed = {e.model_name for e in sched.list_entries(horizon_seconds=selected)} | {"persistence"}
            return default_registry(model_names=needed)
    if args.command == "backfill":
        horizon = parse_horizon_seconds(args.horizon)
        needed = {e.model_name for e in sched.list_entries(horizon_seconds=horizon)} | {"persistence"}
        return default_registry(model_names=needed)
    return default_registry()


def main(
    argv: Sequence[str] | None = None, *, clock: Clock | None = None, registry: ForecasterRegistry | None = None,
    context_loader: ContextLoader | None = None, artifact_store: ForecasterStore | None = None,
    object_store: ObjectStore | None = None, candidate_store: CandidateRegistryStore | None = None,
    env: Mapping[str, str] | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None,
) -> int:
    out, err = stdout or sys.stdout, stderr or sys.stderr
    active_env = os.environ if env is None else env
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    data_dir = pathlib.Path(getattr(args, "data_dir", None) or active_env.get("FORECAST_DATA_DIR", DEFAULT_DATA_DIR))
    db_path = data_dir / "forecasting.sqlite"
    try:
        if args.command == "migrate":
            return _cmd_migrate(args, db_path, out)
        isolated = clock is None and registry is None and context_loader is None and artifact_store is None
        if args.command == "run" and isolated and _parse_horizon_selection(args.horizon) is None:
            with SqliteForecasterScheduleStore(db_path) as probe:
                schema_ver = probe.schema_version
            return run_all_horizons(args, schema_version=schema_ver, isolated=True, data_dir=data_dir, env=active_env, out=out)
        with SqliteForecasterScheduleStore(db_path) as sched, SqliteForecastLogStore(db_path) as flog:
            active_reg = _resolve_cli_registry(args, sched, registry)
            deps = _CliDeps(
                data_dir, active_reg, artifact_store or LocalForecasterStore(data_dir / "models", active_reg),
                context_loader, object_store, candidate_store, clock or SystemClock(), active_env, out, isolated,
            )
            return _dispatch(args, sched, flog, deps)
    except _CLI_ERRORS as exc:
        err.write(f"error: {format_cli_error(exc)}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
