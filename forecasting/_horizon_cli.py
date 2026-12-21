from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TextIO

from forecast_common.clock import Clock
from forecast_common.files import atomic_write_text
from forecasting.base import ContextLoader, ForecasterStore
from forecasting.canonical import (
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_HORIZON_SECONDS_TUPLE,
    format_horizon_slug,
)
from forecasting.forecast_log import SqliteForecastLogStore
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import ForecastContext, HistoryPoint, HistorySpec, SeriesRef
from forecasting.registry import ForecasterRegistry
from forecasting.runner import ActiveForecasterService, ForecasterResolver
from forecasting.schedule_store import SqliteForecasterScheduleStore
from forecasting.snapshot import (
    ACTIVE_MODEL_SECTION_ID,
    active_model_section_id,
    build_active_model_snapshot,
    split_active_model_traces,
)
from forecasting.sqlite_schema import FORECASTING_SCHEMA_V1


class _BatchCachingContextLoader(ContextLoader):

    def __init__(self, inner: ContextLoader) -> None:
        self._inner = inner
        self._cached: tuple[int, int, frozenset[str], frozenset[SeriesRef], InMemoryContextLoader] | None = None

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        return self._inner.resolve_series(ref)

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        return self._inner.list_series(source, level, cohort_before_utc=cohort_before_utc)

    def load_context(self, series: SeriesRef, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
        return self._inner.load_context(series, as_of_utc, history_spec)

    def load_actual(self, series: SeriesRef, target_utc: int) -> HistoryPoint | None:
        return self._inner.load_actual(series, target_utc)

    def load_contexts_batch(
        self, series_refs: Sequence[SeriesRef], as_of_utc: int, history_spec: HistorySpec,
    ) -> dict[SeriesRef, ForecastContext]:
        resolved = [self._inner.resolve_series(ref) for ref in series_refs]
        if self._cached is not None and not history_spec.include_children:
            c_as_of, c_lb, c_covs, c_refs, c_loader = self._cached
            if (
                as_of_utc == c_as_of
                and history_spec.lookback_seconds <= c_lb
                and set(history_spec.covariates).issubset(c_covs)
                and all(ref in c_refs for ref in resolved)
            ):
                return c_loader.load_contexts_batch(resolved, as_of_utc, history_spec)
        loaded = self._inner.load_contexts_batch(series_refs, as_of_utc, history_spec)
        if not history_spec.include_children and loaded:
            recs = [
                InMemorySeriesData(
                    ctx.series, ctx.timezone, ctx.target.points, ctx.target.covariates,
                    cohort_size=ctx.cohort_size, normalize_by_active_entities=ctx.normalize_by_active_entities,
                )
                for ctx in loaded.values()
            ]
            self._cached = (
                as_of_utc, history_spec.lookback_seconds, frozenset(history_spec.covariates),
                frozenset(loaded.keys()), InMemoryContextLoader(recs),
            )
        return loaded


def _write_trace_shards(data_dir: pathlib.Path, shards: Mapping[str, object]) -> None:
    traces_dir = data_dir / "snapshots" / "traces"
    for fname, shard in shards.items():
        atomic_write_text(traces_dir / fname, json.dumps(shard, separators=(",", ":")) + "\n")


def _build_legacy_active_snapshot(slim_snap: Mapping[str, object], sec_id: str) -> dict[str, object]:
    legacy_snap: dict[str, object] = {**slim_snap, "sectionId": ACTIVE_MODEL_SECTION_ID, "title": "Active Forecaster"}
    raw_history = legacy_snap.get("history")
    if isinstance(raw_history, list) and raw_history and isinstance(raw_history[0], Mapping):
        pt = dict(raw_history[0])
        pt["pointId"] = str(pt["pointId"]).replace(f"-{sec_id}", f"-{ACTIVE_MODEL_SECTION_ID}")
        legacy_snap["history"] = [pt]
    return legacy_snap


def _write_horizon_snapshots(
    args: argparse.Namespace, horizon: int, *, data_dir: pathlib.Path,
    sched: SqliteForecasterScheduleStore, flog: SqliteForecastLogStore,
    loader: ContextLoader, clock: Clock,
) -> dict[str, object]:
    sec_id = active_model_section_id(horizon)
    horizon_snap = build_active_model_snapshot(
        sched, flog, loader, clock, horizon_seconds=horizon, window_days=30, section_id=sec_id,
    )
    slim_snap, trace_shards = split_active_model_traces(horizon_snap)
    _write_trace_shards(data_dir, trace_shards)
    horizon_path = data_dir / "snapshots" / sec_id / "latest.json"
    atomic_write_text(horizon_path, json.dumps(slim_snap, separators=(",", ":")) + "\n")
    out: dict[str, object] = {"horizonSnapshotPath": str(horizon_path), "snapshotStatus": slim_snap["status"]}
    if horizon == CANONICAL_HORIZON_SECONDS or args.snapshot_out is not None:
        legacy_snap = _build_legacy_active_snapshot(slim_snap, sec_id)
        snap_path = args.snapshot_out or (data_dir / "snapshots" / ACTIVE_MODEL_SECTION_ID / "latest.json")
        atomic_write_text(snap_path, json.dumps(legacy_snap, separators=(",", ":")) + "\n")
        out["snapshotPath"] = str(snap_path)
    return out


def run_horizon_inproc(
    args: argparse.Namespace,
    horizon: int,
    *,
    data_dir: pathlib.Path,
    sched: SqliteForecasterScheduleStore,
    flog: SqliteForecastLogStore,
    loader: ContextLoader,
    registry: ForecasterRegistry,
    artifact_store: ForecasterStore,
    clock: Clock,
) -> dict[str, object]:
    cached_loader = _BatchCachingContextLoader(loader)
    svc = ActiveForecasterService(
        sched, flog, cached_loader, ForecasterResolver(registry, artifact_store), clock, horizon_seconds=horizon,
    )
    boot = svc.ensure_bootstrapped(bootstrap_days=args.bootstrap_days) if args.bootstrap_days > 0 else None
    if args.bootstrap_days > 0 and boot is not None:
        summary = replace(svc.backfill(days=args.bootstrap_days, bootstrap=False), bootstrapped_entry=boot)
    else:
        summary = svc.issue_due_forecasts(lookback_minutes=args.lookback_minutes)
    payload: dict[str, object] = {"command": "run", "horizonSeconds": horizon, "issue": summary.to_dict()}
    payload.update(
        _write_horizon_snapshots(args, horizon, data_dir=data_dir, sched=sched, flog=flog, loader=cached_loader, clock=clock)
    )
    return payload


def _read_child_result(
    result_path: pathlib.Path, stdout: str, horizon: int
) -> tuple[dict[str, object], bool]:
    raw = result_path.read_text(encoding="utf-8") if result_path.is_file() else stdout
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"horizonSeconds": horizon, "error": f"invalid child JSON: {exc}"}, False
    if not isinstance(parsed, dict):
        return {"horizonSeconds": horizon, "error": "non-object child JSON"}, False
    return parsed, True


def run_horizon_subprocess(
    args: argparse.Namespace,
    horizon: int,
    *,
    data_dir: pathlib.Path,
    env: Mapping[str, str],
) -> tuple[dict[str, object], bool]:
    with tempfile.TemporaryDirectory(prefix="forecast-horizon-") as tmp_dir:
        result_path = pathlib.Path(tmp_dir) / "result.json"
        cmd = [
            sys.executable, "-m", "forecasting.cli", "run",
            "--data-dir", str(data_dir), "--horizon", str(horizon),
            "--bootstrap-days", str(args.bootstrap_days), "--lookback-minutes", str(args.lookback_minutes),
            "--result-out", str(result_path),
        ]
        if horizon == CANONICAL_HORIZON_SECONDS and args.snapshot_out is not None:
            cmd.extend(["--snapshot-out", str(args.snapshot_out)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=dict(env))
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            return {"horizonSeconds": horizon, "error": detail}, False
        return _read_child_result(result_path, proc.stdout, horizon)


def _assemble_multi_run_payload(results: Mapping[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {"command": "run", "horizons": dict(results)}
    primary = results.get(format_horizon_slug(CANONICAL_HORIZON_SECONDS))
    if isinstance(primary, dict):
        for key in ("issue", "snapshotPath", "snapshotStatus"):
            if key in primary:
                payload[key] = primary[key]
    return payload


def run_all_horizons(
    args: argparse.Namespace, *, schema_version: int, isolated: bool, data_dir: pathlib.Path,
    env: Mapping[str, str], out: TextIO, sched: SqliteForecasterScheduleStore | None = None,
    flog: SqliteForecastLogStore | None = None, loader: ContextLoader | None = None,
    registry: ForecasterRegistry | None = None, artifact_store: ForecasterStore | None = None,
    clock: Clock | None = None,
) -> int:
    results: dict[str, object] = {}
    all_ok = True
    for horizon in CANONICAL_HORIZON_SECONDS_TUPLE:
        slug = format_horizon_slug(horizon)
        if schema_version == FORECASTING_SCHEMA_V1 and horizon != CANONICAL_HORIZON_SECONDS:
            results[slug] = {"horizonSeconds": horizon, "skipped": "schema_v1"}
            continue
        if isolated:
            res, ok = run_horizon_subprocess(args, horizon, data_dir=data_dir, env=env)
        else:
            assert sched is not None and flog is not None and loader is not None
            assert registry is not None and artifact_store is not None and clock is not None
            res = run_horizon_inproc(
                args, horizon, data_dir=data_dir, sched=sched, flog=flog,
                loader=loader, registry=registry, artifact_store=artifact_store, clock=clock,
            )
            ok = True
        results[slug], all_ok = res, all_ok and ok
    out.write(json.dumps(_assemble_multi_run_payload(results), indent=2) + "\n")
    return 0 if all_ok else 1
