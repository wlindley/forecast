from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import date, datetime
from typing import TextIO

from forecast_common.clock import Clock, SystemClock
from forecast_common.files import advisory_file_lock, atomic_write_text
from forecast_common.subprocess_util import format_cli_error
from forecast_data.analytics import AnalyticsService
from forecast_data.backup import BackupService, BackupVerificationError
from forecast_data.boundaries import GcsCliObjectStore, HttpClient, ObjectStore, RequestsHttpClient
from forecast_data.ingest import IngestService
from forecast_data.models import PIPELINE_LOCK_FILENAME, SchemaVersionError, align_5m_floor
from forecast_data.pipeline_health import build_pipeline_health_snapshot
from forecast_data.sources import SourceAuthError, SourceRegistry, default_registry, live_enabled_source_ids
from forecast_data.state import StateDb
from forecast_data.storage import DuckDbParquetStore
from forecast_data.web import ForecastHttpServer, create_server

DEFAULT_DATA_DIR = "/var/lib/forecast-data"


def _parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected YYYY-MM-DD date, got {value!r}") from exc


def _add_serve_and_snapshot_subparsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    sv = sub.add_parser("serve", help="Run localhost-only web explorer server")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--memory-limit-mb", type=int, default=256)
    sv.add_argument("--threads", type=int, default=2)
    sv.add_argument("--max-concurrent-queries", type=int, default=2)
    sh = sub.add_parser("snapshot-health", help="Emit pipeline_health SectionSnapshot JSON")
    sh.add_argument("--out", type=pathlib.Path, default=None, help="Optional output file path")
    sh.add_argument("--history-days", type=int, default=30, help="Daily completeness window in days")


def _add_maintenance_subparsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    source_choices: tuple[str, ...],
    default_bucket: str,
) -> None:
    rc = sub.add_parser("reconcile", help="Refresh catalogs, reconcile recent days, and compact to Parquet")
    rc.add_argument("--source", choices=source_choices, default="all")
    rc.add_argument("--days-back", "--nz-days-back", dest="days_back", type=int, default=3)
    rc.add_argument("--buffer-hours", type=int, default=48)
    rc.add_argument("--no-refresh-catalogs", action="store_true")
    cp = sub.add_parser("compact", help="Compact SQLite buffer rows into Parquet")
    cp.add_argument("--older-than-hours", type=int, default=48)
    cp.add_argument("--only-reconciled", action="store_true")
    bk = sub.add_parser("backup", help="Snapshot SQLite + Parquet with SHA-256 manifest and sync to GCS")
    bk.add_argument("--bucket", default=default_bucket, help="GCS URI (default: $FORECAST_BACKUP_BUCKET)")
    bk.add_argument("--buffer-hours", type=int, default=48)
    bk.add_argument("--no-compact", action="store_true")
    rs = sub.add_parser("restore", help="Download, verify SHA-256 + DB integrity, and atomically restore")
    rs.add_argument("--bucket", default=default_bucket, help="GCS URI (default: $FORECAST_BACKUP_BUCKET)")
    rs.add_argument("--snapshot", default="latest")
    rs.add_argument("--catch-up", action="store_true")
    rs.add_argument("--days-back", "--nz-days-back", dest="days_back", type=int, default=3)
    rs.add_argument("--workers", type=int, default=None)
    sn = sub.add_parser("sanitize", help="Check or clean historical observations using source hygiene rules")
    sn.add_argument("--source", choices=source_choices, default="all")
    sn.add_argument("--dry-run", action="store_true")
    sn.add_argument("--fail-on-violations", action="store_true")
    sub.add_parser("verify", help="Verify local SQLite integrity, Parquet readability, and DuckDB views")
    _add_serve_and_snapshot_subparsers(sub)


def _build_parser(
    default_data_dir: str, default_bucket: str, registry: SourceRegistry
) -> argparse.ArgumentParser:
    source_choices = (*registry.source_ids, "all")
    parser = argparse.ArgumentParser(prog="forecast_data", description="Electrical load data pipeline CLI")
    parser.add_argument("--data-dir", default=default_data_dir, help="Data directory (default: $FORECAST_DATA_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)
    bf = sub.add_parser("backfill", help="Resumable historical backfill")
    bf.add_argument("--source", choices=source_choices, default="all")
    bf.add_argument("--start", type=_parse_iso_date, default=None)
    bf.add_argument("--end", type=_parse_iso_date, default=None)
    bf.add_argument("--workers", type=int, default=None)
    bf.add_argument("--entity-id", "--system-id", dest="entity_ids", action="append", default=None)
    bf.add_argument("--fail-fast", action="store_true")
    bf.add_argument("--no-compact", action="store_true")
    pl = sub.add_parser("poll", help="Live poll for recent observations")
    pl.add_argument("--source", choices=source_choices, default="all")
    pl.add_argument("--overlap-minutes", type=int, default=15)
    pl.add_argument("--lookback-minutes", type=int, default=30)
    pl.add_argument("--active-within-days", type=int, default=14)
    pl.add_argument("--workers", type=int, default=None)
    pl.add_argument("--entity-id", "--system-id", dest="entity_ids", action="append", default=None)
    _add_maintenance_subparsers(sub, source_choices, default_bucket)
    return parser


def _target_sources(selected: str, svc: IngestService) -> tuple[str, ...]:
    return svc.source_ids if selected == "all" else (selected,)


def _resolve_backfill_ranges(
    args: argparse.Namespace, svc: IngestService, now_utc: datetime,
) -> list[tuple[str, date, date]]:
    ranges: list[tuple[str, date, date]] = []
    for sid in _target_sources(args.source, svc):
        spec = svc.get_source(sid).spec
        last_completed = spec.last_completed_local_date(now_utc)
        end_date = last_completed if args.end is None else args.end
        if args.end is not None and end_date > last_completed:
            raise ValueError(
                f"--end ({end_date}) for {sid} must be <= last completed local date ({last_completed} in {spec.timezone})"
            )
        start_date = args.start or spec.earliest_date
        if start_date > end_date:
            raise ValueError(f"--start ({start_date}) must be <= --end ({end_date})")
        ranges.append((sid, start_date, end_date))
    return ranges


def _run_backfill(args: argparse.Namespace, svc: IngestService, clock: Clock) -> tuple[dict[str, object], int]:
    ranges = _resolve_backfill_ranges(args, svc, clock.now_utc())
    results = [
        asdict(svc.backfill(
            sid, start_date, end_date, entity_ids=args.entity_ids, workers=args.workers,
            compact=not args.no_compact, fail_fast=args.fail_fast,
        ))
        for sid, start_date, end_date in ranges
    ]
    failed = sum(int(r["failed_items"]) for r in results)
    return {"command": "backfill", "results": results}, (0 if failed == 0 else 1)


def _run_poll(args: argparse.Namespace, svc: IngestService) -> tuple[dict[str, object], int]:
    results = []
    for sid in _target_sources(args.source, svc):
        if args.source == "all" and not svc.get_source(sid).spec.supports_live:
            continue
        results.append(asdict(svc.poll(
            sid, overlap_minutes=args.overlap_minutes, lookback_minutes=args.lookback_minutes,
            active_within_days=args.active_within_days, workers=args.workers, entity_ids=args.entity_ids,
        )))
    failed = sum(int(r["failed_items"]) for r in results)
    return {"command": "poll", "results": results}, (0 if failed == 0 else 1)


def _dispatch(
    args: argparse.Namespace, svc: IngestService, store: DuckDbParquetStore, clock: Clock
) -> tuple[dict[str, object], int]:
    if args.command == "backfill":
        return _run_backfill(args, svc, clock)
    if args.command == "poll":
        return _run_poll(args, svc)
    if args.command == "reconcile":
        targets = None if args.source == "all" else (args.source,)
        res = svc.reconcile(
            days_back=args.days_back, buffer_hours=args.buffer_hours,
            refresh_catalogs=not args.no_refresh_catalogs, source_ids=targets,
        )
        return asdict(res), (0 if res.failed_days == 0 and res.failed_catalogs == 0 else 1)
    cutoff = None if args.older_than_hours <= 0 else align_5m_floor(clock.now_utc()) - args.older_than_hours * 3600
    with advisory_file_lock(store.data_dir / PIPELINE_LOCK_FILENAME):
        comp = store.compact_from_sqlite(cutoff_utc=cutoff, only_reconciled=args.only_reconciled, prune_sqlite=True)
    return asdict(comp), 0


def _run_restore_catch_up(
    store: DuckDbParquetStore, client: HttpClient, clk: Clock, environ: Mapping[str, str],
    registry: SourceRegistry, args: argparse.Namespace,
) -> None:
    sources = registry.create_all(client, environ)
    with StateDb(store.state_db_path) as state:
        svc = IngestService(state, store, clk, sources)
        svc.reconcile(days_back=args.days_back, refresh_catalogs=False)
        for sid, src in sources.items():
            if not src.spec.supports_live:
                continue
            try:
                svc.poll(sid, workers=args.workers)
            except SourceAuthError:
                continue


def _execute_backup_cmd(
    args: argparse.Namespace, store: DuckDbParquetStore, obj_store: ObjectStore,
    client: HttpClient, clk: Clock, environ: Mapping[str, str], registry: SourceRegistry,
) -> tuple[dict[str, object], int]:
    backup_svc = BackupService(store, obj_store, clk)
    if args.command == "verify":
        return asdict(backup_svc.verify()), 0
    if not args.bucket:
        raise ValueError("--bucket or FORECAST_BACKUP_BUCKET is required")
    if args.command == "backup":
        res = backup_svc.backup(args.bucket, compact=not args.no_compact, buffer_hours=args.buffer_hours)
        return asdict(res), 0
    hook = (
        (lambda: _run_restore_catch_up(store, client, clk, environ, registry, args))
        if args.catch_up else None
    )
    return asdict(backup_svc.restore(args.bucket, snapshot_id=args.snapshot, catch_up=hook)), 0


def _run_serve(
    args: argparse.Namespace, data_dir: pathlib.Path, clk: Clock, environ: Mapping[str, str],
    registry: SourceRegistry, serve_runner: Callable[[ForecastHttpServer], None] | None,
) -> tuple[dict[str, object], int]:
    store = DuckDbParquetStore(data_dir, memory_limit_mb=args.memory_limit_mb, threads=args.threads)
    analytics = AnalyticsService(store, clk, registry.specs, max_concurrent_queries=args.max_concurrent_queries)
    server = create_server(
        analytics,
        host=args.host,
        port=args.port,
        snapshots_dir=data_dir / "snapshots",
        live_enabled_sources=live_enabled_source_ids(registry.specs, environ),
        quiet=serve_runner is not None,
    )
    host, port = server.server_address[0], server.server_address[1]
    with server:
        if serve_runner is not None:
            serve_runner(server)
        else:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    return {"command": "serve", "host": host, "port": port}, 0


def _run_snapshot_health(
    args: argparse.Namespace, data_dir: pathlib.Path, clk: Clock,
    environ: Mapping[str, str], registry: SourceRegistry,
) -> tuple[dict[str, object], int]:
    store = DuckDbParquetStore(data_dir)
    analytics = AnalyticsService(store, clk, registry.specs)
    snap = build_pipeline_health_snapshot(
        analytics,
        clk,
        live_enabled_sources=live_enabled_source_ids(registry.specs, environ),
        history_days=args.history_days,
    )
    if args.out is not None:
        atomic_write_text(args.out, json.dumps(snap, sort_keys=True) + "\n")
    return snap, 0


def _run_sanitize(
    args: argparse.Namespace, store: DuckDbParquetStore, registry: SourceRegistry
) -> tuple[dict[str, object], int]:
    targets = registry.source_ids if args.source == "all" else (args.source,)
    lock_ctx = (
        contextlib.nullcontext()
        if args.dry_run
        else advisory_file_lock(store.data_dir / PIPELINE_LOCK_FILENAME)
    )
    with lock_ctx:
        results = [
            asdict(store.run_hygiene(sid, registry.get_spec(sid).hygiene.observation_cleaners, dry_run=args.dry_run))
            for sid in targets
        ]
    flagged = sum(int(r["parquet_rows_flagged"]) + int(r["sqlite_rows_flagged"]) for r in results)
    code = 1 if (args.fail_on_violations and flagged > 0) else 0
    return {"command": "sanitize", "dry_run": args.dry_run, "results": results}, code


def _execute(
    args: argparse.Namespace, client: HttpClient, obj_store: ObjectStore, clk: Clock,
    environ: Mapping[str, str], registry: SourceRegistry,
    serve_runner: Callable[[ForecastHttpServer], None] | None = None,
) -> tuple[dict[str, object], int]:
    data_dir = pathlib.Path(args.data_dir)
    if args.command == "serve":
        return _run_serve(args, data_dir, clk, environ, registry, serve_runner)
    if args.command == "snapshot-health":
        return _run_snapshot_health(args, data_dir, clk, environ, registry)
    store = DuckDbParquetStore(data_dir)
    if args.command == "sanitize":
        return _run_sanitize(args, store, registry)
    if args.command in ("backup", "restore", "verify"):
        return _execute_backup_cmd(args, store, obj_store, client, clk, environ, registry)
    sources = registry.create_all(client, environ)
    with StateDb(store.state_db_path) as state:
        svc = IngestService(state, store, clk, sources)
        return _dispatch(args, svc, store, clk)


def main(
    argv: Sequence[str] | None = None, *, http: HttpClient | None = None,
    object_store: ObjectStore | None = None, clock: Clock | None = None,
    env: Mapping[str, str] | None = None, registry: SourceRegistry | None = None,
    stdout: TextIO | None = None, stderr: TextIO | None = None,
    serve_runner: Callable[[ForecastHttpServer], None] | None = None,
) -> int:
    environ = os.environ if env is None else env
    reg = default_registry() if registry is None else registry
    out, err = (sys.stdout if stdout is None else stdout), (sys.stderr if stderr is None else stderr)
    parser = _build_parser(environ.get("FORECAST_DATA_DIR", DEFAULT_DATA_DIR), environ.get("FORECAST_BACKUP_BUCKET", ""), reg)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        payload, code = _execute(
            args, RequestsHttpClient() if http is None else http,
            GcsCliObjectStore() if object_store is None else object_store,
            SystemClock() if clock is None else clock, environ, reg,
            serve_runner=serve_runner,
        )
    except (SourceAuthError, SchemaVersionError, BackupVerificationError, subprocess.CalledProcessError) as exc:
        print(f"error: {format_cli_error(exc)}", file=err)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=err)
        return 2
    print(json.dumps(payload, sort_keys=True), file=out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
