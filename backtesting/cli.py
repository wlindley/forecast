"""Thin CLI entrypoint for running backtests, validating specs, and listing registries/artifacts.

User docs:
    Run an experiment from a validated YAML/JSON spec or ad-hoc flags:
        python3 -m backtesting run --spec backtesting/presets/canonical_smoke.yaml \\
            --data-dir /var/lib/forecast-data --out-dir out/smoke
    Validate a spec and print its canonical SHA-256 digest:
        python3 -m backtesting validate-spec backtesting/presets/canonical_smoke.yaml
    List registered forecasters, Monte Carlo generators, and built-in metrics:
        python3 -m backtesting list [--json]
    List persisted model artifact manifests in a local artifact store:
        python3 -m backtesting list-artifacts --artifacts-dir /var/lib/forecast-backtest/artifacts

Maintainer docs:
    Top-level entrypoint of the `backtesting` DAG (registered in
    `quality/contract/layers.json`). Contains only CLI parsing, dependency
    wiring, and presentation formatting—zero domain or scoring logic. Accepts
    optional `env`, `clock`, registry, `object_store`, and stream injections so
    boundary tests run deterministically with simple hand-written fakes.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import TextIO

from forecast_common.clock import Clock, SystemClock
from forecast_data import ObjectStore
from forecasting import ForecasterRegistry, LocalForecasterStore, default_registry

from backtesting.checkpoint import BacktestLockError, CheckpointMismatchError
from backtesting.metrics import MetricRegistry, default_metric_registry
from backtesting.monte_carlo import SyntheticGeneratorRegistry, default_generator_registry
from backtesting.runner import compute_spec_sha256
from backtesting.specs import load_experiment_spec


@dataclass(frozen=True)
class _CliDeps:
    env: Mapping[str, str]
    clock: Clock
    forecaster_registry: ForecasterRegistry
    generator_registry: SyntheticGeneratorRegistry
    metric_registry: MetricRegistry
    object_store: ObjectStore | None
    out: TextIO


def _env_str(env: Mapping[str, str], key: str) -> str | None:
    raw = env.get(key, "").strip()
    return raw if raw else None


def _resolve_artifacts_dir(flag: Path | None, env: Mapping[str, str]) -> Path | None:
    if flag is not None:
        return flag
    bt_dir = _env_str(env, "FORECAST_BACKTEST_DIR")
    return Path(bt_dir) / "artifacts" if bt_dir is not None else None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m backtesting",
        description="Run backtests, validate experiment specs, and inspect registries or artifacts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_val = sub.add_parser("validate-spec", help="Load & validate a JSON/YAML ExperimentSpec and print its SHA-256.")
    p_val.add_argument("path", type=Path, help="Path to a .json, .yaml, or .yml ExperimentSpec file.")
    p_val.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_list = sub.add_parser("list", help="List registered forecasters, Monte Carlo generators, and metrics.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_art = sub.add_parser("list-artifacts", help="List saved model manifests in LocalForecasterStore.")
    p_art.add_argument("--artifacts-dir", type=Path, default=None, help="Artifact store root.")
    p_art.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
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
    direct = [{"name": s.name, "version": s.version} for s in deps.forecaster_registry.specs]
    trainable = [{"name": s.name, "version": s.version} for s in deps.forecaster_registry.trainable_specs]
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
            f"{m.artifact_id}\t{m.model_name}:v{m.model_version}\t{m.series.canonical_id}\t"
            f"{m.horizon_seconds}\t{m.target_quantile:g}\t{m.trained_as_of_utc}\n"
        )
    return 0


def _dispatch(args: argparse.Namespace, deps: _CliDeps) -> int:
    if args.command == "validate-spec":
        return _run_validate_spec(args, out=deps.out)
    if args.command == "list":
        return _run_list(args, deps)
    return _run_list_artifacts(args, deps)


def main(
    argv: Sequence[str] | None = None, *, env: Mapping[str, str] | None = None,
    clock: Clock | None = None, forecaster_registry: ForecasterRegistry | None = None,
    generator_registry: SyntheticGeneratorRegistry | None = None, metric_registry: MetricRegistry | None = None,
    object_store: ObjectStore | None = None, stream: TextIO | None = None, err_stream: TextIO | None = None,
) -> int:
    """Execute the `backtesting` CLI and return a POSIX exit code."""
    args = _build_parser().parse_args(argv)
    err = err_stream if err_stream is not None else sys.stderr
    deps = _CliDeps(
        os.environ if env is None else env,
        clock if clock is not None else SystemClock(),
        forecaster_registry if forecaster_registry is not None else default_registry(),
        generator_registry if generator_registry is not None else default_generator_registry(),
        metric_registry if metric_registry is not None else default_metric_registry(),
        object_store,
        stream if stream is not None else sys.stdout,
    )
    try:
        return _dispatch(args, deps)
    except BacktestLockError as exc:
        err.write(f"Lock contention: {exc}\n")
        return 1
    except (CheckpointMismatchError, ValueError, TypeError, KeyError, OSError) as exc:
        err.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
