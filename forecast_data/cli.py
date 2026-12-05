"""Thin CLI entrypoint for `forecast_data` ingestion, compaction, and backup commands.

User docs:
    Run `python3 -m forecast_data.cli [--data-dir PATH] <subcommand> ...`:
    - `backfill`: resumable historical download for `nz_emi`, `heatpump`, or `all`.
    - `poll`: live 5m NZ EMI RTD (`NZ_EMI_API_KEY`) and/or HeatpumpMonitor poll.
    - `reconcile`: refresh catalogs, reconcile recent NZ CSVs, and compact to Parquet.
    - `compact`: manually compact `state.sqlite` buffer rows into monthly Parquet.
    - `backup`: compact, snapshot SQLite, write SHA-256 manifest, and sync to GCS.
    - `restore`: download, verify SHA-256 + DB integrity, swap atomically, and optionally catch up.
    - `verify`: verify local SQLite integrity, Parquet readability, and DuckDB views.
    - `serve`: run the localhost-only (`127.0.0.1:8080`) web explorer server.

Maintainer docs:
    Top of the `forecast_data` DAG. Accepts optional `http`, `object_store`,
    `clock`, `env`, `stdout`, `stderr`, and `serve_runner` overrides on
    `main(...)` so CLI boundary tests run deterministically with hand-written
    fakes.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from typing import TextIO

from forecast_data.analytics import AnalyticsService
from forecast_data.backup import BackupService, BackupVerificationError
from forecast_data.boundaries.clock import Clock, SystemClock
from forecast_data.boundaries.http import HttpClient, RequestsHttpClient
from forecast_data.boundaries.object_store import GcsCliObjectStore, ObjectStore
from forecast_data.ingest import IngestService
from forecast_data.models import align_5m_floor, to_epoch_utc
from forecast_data.sources.heatpump import HeatpumpClient
from forecast_data.sources.nz_emi_hist import EARLIEST_DISPATCH_DATE, NzEmiHistoricalClient
from forecast_data.sources.nz_emi_live import NzEmiAuthError, NzEmiLiveClient
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.web.app import ForecastHttpServer, create_server

DEFAULT_DATA_DIR = "/var/lib/forecast-data"


def _parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected YYYY-MM-DD date, got {value!r}") from exc


def _add_maintenance_subparsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], default_bucket: str
) -> None:
    rc = sub.add_parser("reconcile", help="Refresh catalogs, reconcile NZ CSVs, and compact to Parquet")
    rc.add_argument("--nz-days-back", type=int, default=3)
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
    rs.add_argument("--nz-days-back", type=int, default=3)
    rs.add_argument("--workers", type=int, default=2)
    sub.add_parser("verify", help="Verify local SQLite integrity, Parquet readability, and DuckDB views")
    sv = sub.add_parser("serve", help="Run localhost-only web explorer server")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)


def _build_parser(default_data_dir: str, default_bucket: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forecast_data", description="Electrical load data pipeline CLI")
    parser.add_argument("--data-dir", default=default_data_dir, help="Data directory (default: $FORECAST_DATA_DIR)")
    sub = parser.add_subparsers(dest="command", required=True)
    bf = sub.add_parser("backfill", help="Resumable historical backfill")
    bf.add_argument("--source", choices=("nz_emi", "heatpump", "all"), default="all")
    bf.add_argument("--start", type=_parse_iso_date, default=EARLIEST_DISPATCH_DATE)
    bf.add_argument("--end", type=_parse_iso_date, default=None)
    bf.add_argument("--workers", type=int, default=2)
    bf.add_argument("--system-id", action="append", default=None)
    bf.add_argument("--fail-fast", action="store_true")
    bf.add_argument("--no-compact", action="store_true")
    pl = sub.add_parser("poll", help="Live poll for recent observations")
    pl.add_argument("--source", choices=("nz_emi", "heatpump", "all"), default="all")
    pl.add_argument("--overlap-minutes", type=int, default=15)
    pl.add_argument("--lookback-minutes", type=int, default=30)
    pl.add_argument("--active-within-days", type=int, default=14)
    pl.add_argument("--workers", type=int, default=2)
    pl.add_argument("--system-id", action="append", default=None)
    _add_maintenance_subparsers(sub, default_bucket)
    return parser


def _run_backfill(args: argparse.Namespace, svc: IngestService, clock: Clock) -> tuple[dict[str, object], int]:
    end_date = args.end or (clock.now_utc().date() - timedelta(days=1))
    if args.start > end_date:
        raise ValueError(f"--start ({args.start}) must be <= --end ({end_date})")
    results = []
    if args.source in ("nz_emi", "all"):
        results.append(asdict(svc.backfill_nz(
            args.start, end_date, compact=not args.no_compact, fail_fast=args.fail_fast,
        )))
    if args.source in ("heatpump", "all"):
        start_utc = to_epoch_utc(datetime(args.start.year, args.start.month, args.start.day, tzinfo=timezone.utc))
        next_day = end_date + timedelta(days=1)
        end_utc = to_epoch_utc(datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc))
        results.append(asdict(svc.backfill_heatpump(
            start_utc, end_utc, system_ids=args.system_id, workers=args.workers,
            compact=not args.no_compact, fail_fast=args.fail_fast,
        )))
    failed = sum(int(r["failed_items"]) for r in results)
    return {"command": "backfill", "results": results}, (0 if failed == 0 else 1)


def _run_poll(args: argparse.Namespace, svc: IngestService) -> tuple[dict[str, object], int]:
    results = []
    if args.source in ("nz_emi", "all"):
        results.append(asdict(svc.poll_nz_live(overlap_minutes=args.overlap_minutes)))
    if args.source in ("heatpump", "all"):
        results.append(asdict(svc.poll_heatpump(
            lookback_minutes=args.lookback_minutes, active_within_days=args.active_within_days,
            workers=args.workers, system_ids=args.system_id,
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
        res = svc.reconcile(
            nz_days_back=args.nz_days_back, buffer_hours=args.buffer_hours,
            refresh_catalogs=not args.no_refresh_catalogs,
        )
        return asdict(res), (0 if res.failed_days == 0 else 1)
    cutoff = None if args.older_than_hours <= 0 else align_5m_floor(clock.now_utc()) - args.older_than_hours * 3600
    comp = store.compact_from_sqlite(cutoff_utc=cutoff, only_reconciled=args.only_reconciled, prune_sqlite=True)
    return asdict(comp), 0


def _run_restore_catch_up(
    store: DuckDbParquetStore, client: HttpClient, clk: Clock, api_key: str, args: argparse.Namespace
) -> None:
    nz_live = NzEmiLiveClient(client, api_key) if api_key else None
    with StateDb(store.state_db_path) as state:
        svc = IngestService(
            state, store, clk,
            nz_hist=NzEmiHistoricalClient(client), nz_live=nz_live, heatpump=HeatpumpClient(client),
        )
        svc.reconcile(nz_days_back=args.nz_days_back, refresh_catalogs=False)
        svc.poll_heatpump(workers=args.workers)
        if nz_live is not None:
            svc.poll_nz_live()


def _execute_backup_cmd(
    args: argparse.Namespace, store: DuckDbParquetStore, obj_store: ObjectStore,
    client: HttpClient, clk: Clock, api_key: str,
) -> tuple[dict[str, object], int]:
    backup_svc = BackupService(store, obj_store, clk)
    if args.command == "verify":
        return asdict(backup_svc.verify()), 0
    if not args.bucket:
        raise ValueError("--bucket or FORECAST_BACKUP_BUCKET is required")
    if args.command == "backup":
        res = backup_svc.backup(args.bucket, compact=not args.no_compact, buffer_hours=args.buffer_hours)
        return asdict(res), 0
    hook = (lambda: _run_restore_catch_up(store, client, clk, api_key, args)) if args.catch_up else None
    return asdict(backup_svc.restore(args.bucket, snapshot_id=args.snapshot, catch_up=hook)), 0


def _run_serve(
    args: argparse.Namespace, store: DuckDbParquetStore, clk: Clock,
    serve_runner: Callable[[ForecastHttpServer], None] | None,
) -> tuple[dict[str, object], int]:
    server = create_server(AnalyticsService(store, clk), host=args.host, port=args.port, quiet=serve_runner is not None)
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


def _execute(
    args: argparse.Namespace, client: HttpClient, obj_store: ObjectStore, clk: Clock, api_key: str,
    serve_runner: Callable[[ForecastHttpServer], None] | None = None,
) -> tuple[dict[str, object], int]:
    store = DuckDbParquetStore(pathlib.Path(args.data_dir))
    if args.command == "serve":
        return _run_serve(args, store, clk, serve_runner)
    if args.command in ("backup", "restore", "verify"):
        return _execute_backup_cmd(args, store, obj_store, client, clk, api_key)
    nz_live = NzEmiLiveClient(client, api_key) if api_key else None
    with StateDb(store.state_db_path) as state:
        svc = IngestService(
            state, store, clk,
            nz_hist=NzEmiHistoricalClient(client), nz_live=nz_live, heatpump=HeatpumpClient(client),
        )
        return _dispatch(args, svc, store, clk)


def main(
    argv: Sequence[str] | None = None,
    *,
    http: HttpClient | None = None,
    object_store: ObjectStore | None = None,
    clock: Clock | None = None,
    env: Mapping[str, str] | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    serve_runner: Callable[[ForecastHttpServer], None] | None = None,
) -> int:
    """Parse CLI arguments, execute the requested subcommand, and return exit code."""
    environ = os.environ if env is None else env
    out, err = (sys.stdout if stdout is None else stdout), (sys.stderr if stderr is None else stderr)
    parser = _build_parser(environ.get("FORECAST_DATA_DIR", DEFAULT_DATA_DIR), environ.get("FORECAST_BACKUP_BUCKET", ""))
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        payload, code = _execute(
            args, RequestsHttpClient() if http is None else http,
            GcsCliObjectStore() if object_store is None else object_store,
            SystemClock() if clock is None else clock, environ.get("NZ_EMI_API_KEY", "").strip(),
            serve_runner=serve_runner,
        )
    except (NzEmiAuthError, BackupVerificationError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=err)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=err)
        return 2
    print(json.dumps(payload, sort_keys=True), file=out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
