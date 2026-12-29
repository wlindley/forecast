from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Final

from forecast_common.files import atomic_write_text
from forecast_common.validation import require_non_empty_str, require_pos_int, validate_path_id
from forecasting import ComputeTier, ForecasterRegistry, ForecasterStore, default_registry

from backtesting.engine import (
    BacktestRunResult,
    SeriesModelResult,
    SkippedModelRecord,
    check_candidate_horizon_compatibility,
)
from backtesting.incremental import IncrementalPlan
from backtesting.runner import PREDICTION_CSV_COLUMNS, compute_spec_sha256
from backtesting.snapshot import TRACES_FILENAME, load_traces_file, write_traces_file
from backtesting.specs import ExperimentSpec, ModelCandidateSpec, ModelKind

SHARD_PLAN_SCHEMA_VERSION: Final[int] = 1
FAST_SHARD_BASE_ID: Final[str] = "fast-baselines"
MAX_FAST_MODELS_PER_SHARD: Final[int] = 4
MAX_HEAVY_SERIES_PER_SHARD: Final[int] = 3

_SHARD_KEYS = frozenset({"shard_id", "pass_name", "spec", "compute_tier"})
_PASS_REQ_KEYS = frozenset({"pass_name", "run_id", "spec", "merge_leaderboard", "incremental_plan", "shards"})
_PASS_ALL_KEYS = _PASS_REQ_KEYS | frozenset({"skipped_models"})
_RUN_PLAN_KEYS = frozenset({"schema_version", "run_id", "event_name", "passes"})

__all__ = [
    "FAST_SHARD_BASE_ID",
    "MAX_FAST_MODELS_PER_SHARD",
    "MAX_HEAVY_SERIES_PER_SHARD",
    "SHARD_PLAN_SCHEMA_VERSION",
    "PassPlan",
    "ShardMergeResult",
    "ShardSpec",
    "ShardedRunPlan",
    "merge_pass_results",
    "partition_compatible_models",
    "plan_shards",
    "resolve_candidate_compute_tier",
]


def _validate_keys(
    data: object, expected: frozenset[str], context: str, *, required: frozenset[str] | None = None,
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    req = expected if required is None else required
    keys = set(data.keys())
    unknown, missing = sorted(str(k) for k in keys - expected), sorted(req - keys)
    if unknown or missing:
        raise ValueError(f"Invalid keys in {context}: unknown={unknown}, missing={missing}")
    return data


@dataclass(frozen=True)
class ShardSpec:

    shard_id: str
    pass_name: str
    spec: ExperimentSpec
    compute_tier: ComputeTier

    def __post_init__(self) -> None:
        validate_path_id(self.shard_id, "shard_id", max_len=128)
        validate_path_id(self.pass_name, "pass_name", max_len=64)
        if not isinstance(self.spec, ExperimentSpec):
            raise TypeError(f"spec must be ExperimentSpec, got {type(self.spec).__name__}")
        if not isinstance(self.compute_tier, ComputeTier):
            raise ValueError(f"compute_tier must be ComputeTier, got {self.compute_tier!r}")

    def matrix_entry(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "pass_name": self.pass_name,
            "compute_tier": self.compute_tier.value,
            "models": [m.alias for m in self.spec.models],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "pass_name": self.pass_name,
            "spec": self.spec.to_dict(),
            "compute_tier": self.compute_tier.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardSpec:
        m = _validate_keys(data, _SHARD_KEYS, "ShardSpec")
        return cls(
            shard_id=m["shard_id"],
            pass_name=m["pass_name"],
            spec=ExperimentSpec.from_dict(m["spec"]),
            compute_tier=ComputeTier(m["compute_tier"]),
        )


@dataclass(frozen=True)
class PassPlan:

    pass_name: str
    run_id: str
    spec: ExperimentSpec
    merge_leaderboard: bool = False
    incremental_plan: IncrementalPlan | None = None
    shards: tuple[ShardSpec, ...] = ()
    skipped_models: tuple[SkippedModelRecord, ...] = ()

    def __post_init__(self) -> None:
        validate_path_id(self.pass_name, "pass_name", max_len=64)
        validate_path_id(self.run_id, "run_id", max_len=128)
        if not isinstance(self.spec, ExperimentSpec):
            raise TypeError(f"spec must be ExperimentSpec, got {type(self.spec).__name__}")
        if not isinstance(self.merge_leaderboard, bool):
            raise ValueError("merge_leaderboard must be bool")
        if self.incremental_plan is not None and not isinstance(self.incremental_plan, IncrementalPlan):
            raise TypeError("incremental_plan must be IncrementalPlan or None")
        if not isinstance(self.shards, tuple) or not self.shards:
            raise ValueError("shards must be a non-empty tuple of ShardSpec")
        if not isinstance(self.skipped_models, tuple) or any(not isinstance(s, SkippedModelRecord) for s in self.skipped_models):
            raise ValueError("skipped_models must be a tuple of SkippedModelRecord")
        seen: set[str] = set()
        for shard in self.shards:
            if not isinstance(shard, ShardSpec):
                raise TypeError(f"shards entries must be ShardSpec, got {type(shard).__name__}")
            if shard.pass_name != self.pass_name or shard.shard_id in seen:
                raise ValueError(f"Invalid or duplicate shard {shard.shard_id!r} in pass {self.pass_name!r}")
            seen.add(shard.shard_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_name": self.pass_name,
            "run_id": self.run_id,
            "spec": self.spec.to_dict(),
            "merge_leaderboard": self.merge_leaderboard,
            "incremental_plan": None if self.incremental_plan is None else self.incremental_plan.to_dict(),
            "shards": [s.to_dict() for s in self.shards],
            "skipped_models": [s.to_dict() for s in self.skipped_models],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PassPlan:
        m = _validate_keys(data, _PASS_ALL_KEYS, "PassPlan", required=_PASS_REQ_KEYS)
        raw_inc, raw_shards = m["incremental_plan"], m["shards"]
        raw_skipped = m.get("skipped_models", ())
        if not isinstance(raw_shards, list) or not isinstance(raw_skipped, (list, tuple)):
            raise ValueError("shards and skipped_models must be JSON lists")
        return cls(
            pass_name=m["pass_name"],
            run_id=m["run_id"],
            spec=ExperimentSpec.from_dict(m["spec"]),
            merge_leaderboard=m["merge_leaderboard"],
            incremental_plan=None if raw_inc is None else IncrementalPlan.from_dict(raw_inc),
            shards=tuple(ShardSpec.from_dict(item) for item in raw_shards),
            skipped_models=tuple(SkippedModelRecord.from_dict(item) for item in raw_skipped),
        )


@dataclass(frozen=True)
class ShardedRunPlan:

    schema_version: int
    run_id: str
    event_name: str
    passes: tuple[PassPlan, ...]

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != SHARD_PLAN_SCHEMA_VERSION:
            raise ValueError(f"Unsupported sharded plan schema_version: {self.schema_version!r}")
        validate_path_id(self.run_id, "run_id", max_len=128)
        require_non_empty_str(self.event_name, "event_name", trimmed=True)
        seen_passes: set[str] = set()
        seen_shards: set[str] = set()
        for p in self.passes:
            if not isinstance(p, PassPlan) or p.pass_name in seen_passes:
                raise ValueError(f"Invalid or duplicate pass in ShardedRunPlan: {p!r}")
            seen_passes.add(p.pass_name)
            for s in p.shards:
                if s.shard_id in seen_shards:
                    raise ValueError(f"Duplicate shard_id across passes: {s.shard_id!r}")
                seen_shards.add(s.shard_id)

    @property
    def all_shards(self) -> tuple[ShardSpec, ...]:
        return tuple(s for p in self.passes for s in p.shards)

    @property
    def has_shards(self) -> bool:
        return bool(self.all_shards)

    def get_shard(self, shard_id: str) -> ShardSpec:
        for shard in self.all_shards:
            if shard.shard_id == shard_id:
                return shard
        raise KeyError(f"Unknown shard_id: {shard_id!r}")

    def to_matrix_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {"include": [s.matrix_entry() for s in self.all_shards]}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "event_name": self.event_name,
            "passes": [p.to_dict() for p in self.passes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardedRunPlan:
        m = _validate_keys(data, _RUN_PLAN_KEYS, "ShardedRunPlan")
        raw_passes = m["passes"]
        if not isinstance(raw_passes, list):
            raise ValueError("passes must be a JSON list")
        return cls(
            schema_version=m["schema_version"],
            run_id=m["run_id"],
            event_name=m["event_name"],
            passes=tuple(PassPlan.from_dict(p) for p in raw_passes),
        )


@dataclass(frozen=True)
class ShardMergeResult:

    run_result: BacktestRunResult
    completed_shards: tuple[str, ...]
    failed_shards: tuple[str, ...] = ()
    missing_models: tuple[str, ...] = ()
    trained_artifact_ids: tuple[str, ...] = ()
    traces_path: Path | None = None

    @property
    def is_partial(self) -> bool:
        return bool(self.failed_shards)


def resolve_candidate_compute_tier(
    candidate: ModelCandidateSpec,
    forecaster_registry: ForecasterRegistry,
    forecaster_store: ForecasterStore | None = None,
) -> ComputeTier:
    if candidate.kind is ModelKind.DIRECT:
        return forecaster_registry.create(candidate.name, candidate.params_dict).spec.compute_tier
    if candidate.kind is ModelKind.TRAINABLE:
        return forecaster_registry.get_trainable_spec(candidate.name).compute_tier
    if forecaster_store is not None and candidate.artifact_id is not None:
        return forecaster_store.load(candidate.artifact_id).forecaster.spec.compute_tier
    if candidate.name in forecaster_registry.names:
        return forecaster_registry.get_spec(candidate.name).compute_tier
    if candidate.name in forecaster_registry.trainable_names:
        return forecaster_registry.get_trainable_spec(candidate.name).compute_tier
    return ComputeTier.FAST


def _shard_id_for(pass_name: str, base: str) -> str:
    return base if pass_name == "main" else f"{pass_name}-{base}"


def partition_compatible_models(
    models: tuple[ModelCandidateSpec, ...],
    horizons_seconds: tuple[int, ...],
    forecaster_registry: ForecasterRegistry | None = None,
    *,
    forecaster_store: ForecasterStore | None = None,
) -> tuple[tuple[ModelCandidateSpec, ...], tuple[SkippedModelRecord, ...]]:
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    compatible: list[ModelCandidateSpec] = []
    skipped: list[SkippedModelRecord] = []
    for cand in models:
        any_ok = False
        for horizon in horizons_seconds:
            ok, reason = check_candidate_horizon_compatibility(
                cand, horizon, forecaster_registry=reg, forecaster_store=forecaster_store,
            )
            if ok:
                any_ok = True
            else:
                skipped.append(
                    SkippedModelRecord(cand.alias, cand.name, cand.kind, horizon, reason or "incompatible horizon")
                )
        if any_ok:
            compatible.append(cand)
    return tuple(compatible), tuple(skipped)


def _build_fast_shards(
    spec: ExperimentSpec, pass_name: str, fast_models: list[ModelCandidateSpec], max_models: int,
) -> list[ShardSpec]:
    if not fast_models:
        return []
    cap = 1 if all(m.kind is ModelKind.TRAINABLE for m in fast_models) else max_models
    if len(fast_models) <= cap:
        return [ShardSpec(_shard_id_for(pass_name, FAST_SHARD_BASE_ID), pass_name, replace(spec, models=tuple(fast_models)), ComputeTier.FAST)]
    shards: list[ShardSpec] = []
    for idx, start in enumerate(range(0, len(fast_models), cap), start=1):
        chunk = tuple(fast_models[start : start + cap])
        shards.append(ShardSpec(_shard_id_for(pass_name, f"{FAST_SHARD_BASE_ID}-{idx}"), pass_name, replace(spec, models=chunk), ComputeTier.FAST))
    return shards


def _build_heavy_shards(
    spec: ExperimentSpec, pass_name: str, cand: ModelCandidateSpec, max_series: int,
) -> list[ShardSpec]:
    if cand.kind is ModelKind.TRAINABLE or len(spec.series) <= max_series:
        return [ShardSpec(_shard_id_for(pass_name, cand.alias), pass_name, replace(spec, models=(cand,)), ComputeTier.HEAVY)]
    shards: list[ShardSpec] = []
    for idx, start in enumerate(range(0, len(spec.series), max_series), start=1):
        s_chunk = spec.series[start : start + max_series]
        shards.append(ShardSpec(_shard_id_for(pass_name, f"{cand.alias}-s{idx}"), pass_name, replace(spec, models=(cand,), series=s_chunk), ComputeTier.HEAVY))
    return shards


def plan_shards(
    spec: ExperimentSpec,
    forecaster_registry: ForecasterRegistry | None = None,
    *,
    pass_name: str = "main",
    forecaster_store: ForecasterStore | None = None,
    max_fast_models_per_shard: int = MAX_FAST_MODELS_PER_SHARD,
    max_heavy_series_per_shard: int = MAX_HEAVY_SERIES_PER_SHARD,
) -> tuple[ShardSpec, ...]:
    if not isinstance(spec, ExperimentSpec):
        raise TypeError(f"spec must be ExperimentSpec, got {type(spec).__name__}")
    validate_path_id(pass_name, "pass_name", max_len=64)
    fast_cap = require_pos_int(max_fast_models_per_shard, "max_fast_models_per_shard")
    series_cap = require_pos_int(max_heavy_series_per_shard, "max_heavy_series_per_shard")
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    fast_models: list[ModelCandidateSpec] = []
    heavy_models: list[ModelCandidateSpec] = []
    for cand in spec.models:
        tier = resolve_candidate_compute_tier(cand, reg, forecaster_store)
        (heavy_models if tier is ComputeTier.HEAVY else fast_models).append(cand)
    shards = _build_fast_shards(spec, pass_name, fast_models, fast_cap)
    for cand in heavy_models:
        shards.extend(_build_heavy_shards(spec, pass_name, cand, series_cap))
    return tuple(shards)


def _specs_match_except_models_and_series(parent: ExperimentSpec, shard_spec: ExperimentSpec) -> bool:
    p_dict = {k: v for k, v in parent.to_dict().items() if k not in ("models", "series")}
    s_dict = {k: v for k, v in shard_spec.to_dict().items() if k not in ("models", "series")}
    return p_dict == s_dict


def _load_and_validate_shard(
    pass_plan: PassPlan,
    shard: ShardSpec,
    shard_dir: Path,
    seen_slices: set[tuple[str, str]],
) -> tuple[BacktestRunResult, Path]:
    result_path = shard_dir / "run_result.json"
    result = BacktestRunResult.from_dict(json.loads(result_path.read_text(encoding="utf-8")))
    if not _specs_match_except_models_and_series(pass_plan.spec, result.spec):
        raise ValueError(f"Shard {shard.shard_id!r} spec fields do not match parent pass spec")
    expected_aliases = tuple(m.alias for m in shard.spec.models)
    actual_aliases = tuple(m.alias for m in result.spec.models)
    if actual_aliases != expected_aliases:
        raise ValueError(f"Shard {shard.shard_id!r} models {actual_aliases!r} != expected {expected_aliases!r}")
    expected_series = tuple(s.canonical_id for s in shard.spec.series)
    actual_series = tuple(s.canonical_id for s in result.spec.series)
    if actual_series != expected_series:
        raise ValueError(f"Shard {shard.shard_id!r} series {actual_series!r} != expected {expected_series!r}")
    for alias in actual_aliases:
        for sid in actual_series:
            if (alias, sid) in seen_slices:
                raise ValueError(f"Duplicate model/series slice across shards: ({alias!r}, {sid!r})")
            seen_slices.add((alias, sid))
    for row in result.results:
        if row.model_alias not in expected_aliases:
            raise ValueError(f"Shard {shard.shard_id!r} returned unexpected result for {row.model_alias!r}")
    return result, shard_dir


def _collect_present_shards(
    pass_plan: PassPlan, shard_dirs: Mapping[str, Path | str], *, allow_partial: bool,
) -> tuple[list[tuple[ShardSpec, Path]], tuple[str, ...], tuple[str, ...]]:
    expected_ids = {s.shard_id for s in pass_plan.shards}
    extra = sorted(set(shard_dirs) - expected_ids)
    if extra:
        raise ValueError(f"Unexpected shard directories for pass {pass_plan.pass_name!r}: {extra}")
    present: list[tuple[ShardSpec, Path]] = []
    failed: list[str] = []
    missing_models: list[str] = []
    for shard in pass_plan.shards:
        raw_dir = shard_dirs.get(shard.shard_id)
        sdir = Path(raw_dir) if raw_dir is not None else None
        if sdir is not None and (sdir / "run_result.json").is_file():
            present.append((shard, sdir))
        else:
            failed.append(shard.shard_id)
            missing_models.extend(m.alias for m in shard.spec.models)
    if failed and not allow_partial:
        raise ValueError(f"Missing shard outputs for pass {pass_plan.pass_name!r}: {failed}")
    if not present:
        raise ValueError(f"No shard outputs available to merge for pass {pass_plan.pass_name!r}")
    return present, tuple(failed), tuple(dict.fromkeys(missing_models))


def _concat_prediction_csvs(shard_dirs: list[Path], out_path: Path) -> Path | None:
    csv_paths = [d / "predictions.csv" for d in shard_dirs if (d / "predictions.csv").is_file()]
    if not csv_paths:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=".predictions.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out_fh:
            writer = csv.writer(out_fh)
            writer.writerow(PREDICTION_CSV_COLUMNS)
            for path in csv_paths:
                with path.open("r", encoding="utf-8", newline="") as in_fh:
                    reader = csv.reader(in_fh)
                    header = next(reader, None)
                    if header is None or tuple(header) != PREDICTION_CSV_COLUMNS:
                        raise ValueError(f"Invalid predictions.csv header in {path}: {header!r}")
                    writer.writerows(reader)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _copy_shard_trained_artifacts(shard_dirs: list[Path], results: list[SeriesModelResult], out_dir: Path) -> tuple[str, ...]:
    copied: list[str] = []
    seen: set[str] = set()
    for row in results:
        if row.saved_artifact is None or row.saved_artifact.artifact_id in seen:
            continue
        aid = row.saved_artifact.artifact_id
        for sdir in shard_dirs:
            src = sdir / "artifacts" / aid
            if (src / "manifest.json").is_file() and (src / "payload.bin").is_file():
                dst = out_dir / "artifacts" / aid
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / "manifest.json", dst / "manifest.json")
                shutil.copy2(src / "payload.bin", dst / "payload.bin")
                seen.add(aid)
                copied.append(aid)
                break
    return tuple(copied)


def _order_merged_results(spec: ExperimentSpec, results: list[SeriesModelResult]) -> tuple[SeriesModelResult, ...]:
    model_order = {m.alias: idx for idx, m in enumerate(spec.models)}
    series_order = {s.canonical_id: idx for idx, s in enumerate(spec.series)}
    horizon_order = {h: idx for idx, h in enumerate(spec.horizons_seconds)}
    quantile_order = {q: idx for idx, q in enumerate(spec.target_quantiles)}
    return tuple(
        sorted(
            results,
            key=lambda r: (
                model_order.get(r.model_alias, len(model_order)),
                series_order.get(r.series.canonical_id, len(series_order)),
                r.series.canonical_id,
                horizon_order.get(r.horizon_seconds, len(horizon_order)),
                quantile_order.get(r.target_quantile, len(quantile_order)),
            ),
        )
    )


def _merge_skipped_models(
    pass_plan: PassPlan, loaded: list[tuple[BacktestRunResult, Path]],
) -> tuple[SkippedModelRecord, ...]:
    merged: dict[tuple[str, int], SkippedModelRecord] = {}
    for rec in pass_plan.skipped_models:
        merged[(rec.model_alias, rec.horizon_seconds)] = rec
    for res, _ in loaded:
        for rec in res.skipped_models:
            merged[(rec.model_alias, rec.horizon_seconds)] = rec
    return tuple(merged.values())


def _merge_shard_traces(shard_dirs: list[Path], out_path: Path) -> Path | None:
    trace_files = [d / TRACES_FILENAME for d in shard_dirs]
    if not trace_files or not all(p.is_file() for p in trace_files):
        return None
    merged: list[dict[str, Any]] = []
    for path in trace_files:
        items = load_traces_file(path)
        if items is not None:
            merged.extend(items)
    merged.sort(key=lambda r: (str(r["seriesId"]), str(r["modelAlias"]), int(r["horizonSeconds"]), float(r["targetQuantile"])))
    return write_traces_file(merged, out_path)


def _write_merged_result(
    pass_plan: PassPlan, loaded: list[tuple[BacktestRunResult, Path]], out_path: Path,
) -> tuple[BacktestRunResult, tuple[str, ...], Path | None]:
    out_path.mkdir(parents=True, exist_ok=True)
    present_dirs = [sdir for _, sdir in loaded]
    all_rows = [row for res, _ in loaded for row in res.results]
    ordered_rows = _order_merged_results(pass_plan.spec, all_rows)
    traces_path = _merge_shard_traces(present_dirs, out_path / TRACES_FILENAME)
    pred_path = None if traces_path is not None else _concat_prediction_csvs(present_dirs, out_path / "predictions.csv")
    trained_ids = _copy_shard_trained_artifacts(present_dirs, all_rows, out_path)
    merged = BacktestRunResult(
        run_id=pass_plan.run_id,
        spec=pass_plan.spec,
        spec_sha256=compute_spec_sha256(pass_plan.spec),
        started_utc=min(res.started_utc for res, _ in loaded),
        completed_utc=max(res.completed_utc for res, _ in loaded),
        results=ordered_rows,
        predictions_path=None if pred_path is None else str(pred_path),
        skipped_models=_merge_skipped_models(pass_plan, loaded),
    )
    atomic_write_text(out_path / "run_result.json", json.dumps(merged.to_dict(), indent=2, sort_keys=True) + "\n")
    return merged, trained_ids, traces_path


def merge_pass_results(
    pass_plan: PassPlan,
    shard_dirs: Mapping[str, Path | str],
    out_dir: Path | str,
    *,
    allow_partial: bool = False,
) -> ShardMergeResult:
    if not isinstance(pass_plan, PassPlan):
        raise TypeError(f"pass_plan must be PassPlan, got {type(pass_plan).__name__}")
    present, failed_shards, missing_models = _collect_present_shards(pass_plan, shard_dirs, allow_partial=allow_partial)
    seen_slices: set[tuple[str, str]] = set()
    loaded = [_load_and_validate_shard(pass_plan, shard, sdir, seen_slices) for shard, sdir in present]
    expected_slices = {(m.alias, s.canonical_id) for m in pass_plan.spec.models for s in pass_plan.spec.series}
    if not allow_partial and seen_slices != expected_slices:
        raise ValueError("Merged shards do not cover parent spec slices exactly")
    merged, trained_ids, traces_path = _write_merged_result(pass_plan, loaded, Path(out_dir))
    return ShardMergeResult(
        run_result=merged,
        completed_shards=tuple(shard.shard_id for shard, _ in present),
        failed_shards=failed_shards,
        missing_models=missing_models,
        trained_artifact_ids=trained_ids,
        traces_path=traces_path,
    )
