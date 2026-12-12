"""Canonical candidate extraction and GCS candidate registry publishing for backtesting.

User docs:
    Call `extract_canonical_candidates(run_result, artifact_bucket_uri=...)` to
    convert canonical walk-forward `BacktestRunResult` slices into validated
    `CandidateRecord` entries, or `publish_candidates(run_result, store, clock,
    ...)` to sync missing local model artifacts to GCS and upsert canonical
    candidates into `candidates.json`.

Maintainer docs:
    Sits alongside `backtesting.engine` in the strict one-way `backtesting` DAG
    (depends only on stdlib, `forecast_common`, `forecast_data`, public
    `forecasting`, `backtesting.engine`, and `backtesting.specs`). Artifacts
    are always synced to GCS before `candidates.json` is written so promotion
    never observes a dangling `artifact_id`.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from forecast_common.clock import Clock
from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_non_neg_int,
)
from forecast_data import ObjectStore, to_epoch_utc
from forecasting import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    CandidateRecord,
    CandidateRegistry,
    CandidateRegistryStore,
    CandidateSeriesScore,
    CanonicalSeriesTarget,
    ForecasterStore,
    GcsCandidateRegistryStore,
    LocalForecasterStore,
    ParamValue as CandidateParamValue,
    require_aligned_span,
    validate_artifact_id,
    validate_forecaster_id,
    validate_gcs_uri,
)

from backtesting.engine import BacktestRunResult, SeriesModelResult
from backtesting.specs import ModelCandidateSpec, ModelKind, RunMode

_MAX_FORECASTER_ID_LEN = 128


@dataclass(frozen=True)
class CandidatePublishSummary:
    """Immutable outcome of extracting and publishing canonical candidates."""

    extracted_count: int
    published_count: int
    registry_size: int
    synced_artifact_ids: tuple[str, ...] = ()
    registry_uri: str | None = None
    skipped: bool = False
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        ext = require_non_neg_int(self.extracted_count, "extracted_count")
        pub = require_non_neg_int(self.published_count, "published_count")
        size = require_non_neg_int(self.registry_size, "registry_size")
        if not isinstance(self.synced_artifact_ids, tuple):
            raise ValueError("synced_artifact_ids must be a tuple of artifact IDs")
        for aid in self.synced_artifact_ids:
            validate_artifact_id(aid)
        if not isinstance(self.skipped, bool):
            raise ValueError(f"skipped must be bool, got {self.skipped!r}")
        if self.skipped:
            if pub != 0 or self.registry_uri is not None:
                raise ValueError("Skipped publish summary cannot set published_count or registry_uri")
            require_non_empty_str(self.skip_reason, "skip_reason", trimmed=True)
            return
        if pub != ext or pub == 0 or size < pub:
            raise ValueError("Non-skipped publish summary must have 0 < published_count == extracted_count <= registry_size")
        require_non_empty_str(self.registry_uri, "registry_uri", trimmed=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "extracted_count": self.extracted_count,
            "published_count": self.published_count,
            "registry_size": self.registry_size,
            "synced_artifact_ids": list(self.synced_artifact_ids),
            "registry_uri": self.registry_uri,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
        }


def _validate_targets(targets: Sequence[CanonicalSeriesTarget]) -> tuple[str, ...]:
    if not targets or any(not isinstance(t, CanonicalSeriesTarget) for t in targets):
        raise ValueError("targets must be a non-empty sequence of CanonicalSeriesTarget")
    ids = tuple(t.series_id for t in targets)
    if len(set(ids)) != len(ids):
        raise ValueError("targets must have unique series_id values")
    return ids


def _validate_quantile(value: object) -> float:
    q = require_finite_float(value, "target_quantile")
    if not (0.0 < q < 1.0):
        raise ValueError(f"target_quantile must be strictly in (0, 1), got {q!r}")
    return q


def _build_forecaster_id(alias: str, model_version: str) -> str:
    suffix = f"@{model_version}"
    max_prefix = _MAX_FORECASTER_ID_LEN - len(suffix)
    if max_prefix <= 0:
        raise ValueError(f"model_version too long for forecaster_id: {model_version!r}")
    prefix = alias[:max_prefix].rstrip(".") or alias[0]
    return validate_forecaster_id(f"{prefix}{suffix}")


def _extract_scalar_params(cand_spec: ModelCandidateSpec) -> tuple[tuple[str, CandidateParamValue], ...] | None:
    out: list[tuple[str, CandidateParamValue]] = []
    for key, val in cand_spec.params:
        if isinstance(val, (bool, int, str)):
            out.append((key, val))
        elif isinstance(val, float) and math.isfinite(val):
            out.append((key, val))
        else:
            return None
    return tuple(out)


def _resolve_candidate_binding(
    cand_spec: ModelCandidateSpec,
    slices: tuple[SeriesModelResult, ...],
    bucket_uri: str | None,
) -> tuple[tuple[tuple[str, CandidateParamValue], ...], str | None, str | None] | None:
    if cand_spec.kind is ModelKind.DIRECT:
        params = _extract_scalar_params(cand_spec)
        return None if params is None else (params, None, None)
    if cand_spec.kind is ModelKind.ARTIFACT:
        assert cand_spec.artifact_id is not None
        uri = f"{bucket_uri}/{cand_spec.artifact_id}" if bucket_uri is not None else None
        return (), cand_spec.artifact_id, uri
    # ModelKind.TRAINABLE: require one shared final artifact across all canonical slices.
    saved = [s.saved_artifact for s in slices]
    if any(item is None for item in saved):
        return None
    art_ids = {item.artifact_id for item in saved if item is not None}
    if len(art_ids) != 1:
        return None
    first = saved[0]
    assert first is not None
    gcs_uri = first.gcs_uri or (f"{bucket_uri}/{first.artifact_id}" if bucket_uri is not None else None)
    return (), first.artifact_id, gcs_uri


def _to_series_score(res: SeriesModelResult) -> CandidateSeriesScore:
    s = res.overall
    return CandidateSeriesScore(
        series_id=res.series.canonical_id,
        evaluated_slots=s.evaluated_slots,
        total_slots=s.total_slots,
        normalized_pinball_pct=s.normalized_pinball_pct,
        abstention_rate_pct=s.abstention_rate_pct,
        mean_pinball_kw=s.mean_pinball_kw,
        coverage_pct=s.coverage_pct,
        pinball_skill_score=s.pinball_skill_score,
    )


def _build_candidate_record(
    run_result: BacktestRunResult, cand_spec: ModelCandidateSpec, slices: tuple[SeriesModelResult, ...],
    bucket_uri: str | None, horizon_seconds: int, target_quantile: float,
) -> CandidateRecord | None:
    if len({(s.model_name, s.model_version) for s in slices}) != 1:
        return None
    model_name, model_version = slices[0].model_name, slices[0].model_version
    binding = _resolve_candidate_binding(cand_spec, slices, bucket_uri)
    if binding is None:
        return None
    params, artifact_id, artifact_gcs_uri = binding
    return CandidateRecord(
        forecaster_id=_build_forecaster_id(cand_spec.alias, model_version),
        model_name=model_name, model_version=model_version, params=params,
        artifact_id=artifact_id, artifact_gcs_uri=artifact_gcs_uri,
        horizon_seconds=horizon_seconds, target_quantile=target_quantile,
        run_id=run_result.run_id, run_mode=run_result.spec.mode.value, spec_sha256=run_result.spec_sha256,
        subset_start_utc=run_result.spec.subset.start_utc, subset_end_utc=run_result.spec.subset.end_utc,
        evaluated_at_utc=run_result.completed_utc, series_scores=tuple(_to_series_score(s) for s in slices),
    )


def _group_canonical_slices(
    results: Sequence[SeriesModelResult], horizon_seconds: int, target_quantile: float,
) -> dict[str, dict[str, SeriesModelResult]]:
    by_alias: dict[str, dict[str, SeriesModelResult]] = {}
    for res in results:
        if res.horizon_seconds == horizon_seconds and res.target_quantile == target_quantile:
            by_alias.setdefault(res.model_alias, {})[res.series.canonical_id] = res
    return by_alias


def extract_canonical_candidates(
    run_result: BacktestRunResult, *, artifact_bucket_uri: str | None = None,
    targets: Sequence[CanonicalSeriesTarget] = CANONICAL_BENCHMARK_TARGETS,
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS, target_quantile: float = CANONICAL_TARGET_QUANTILE,
) -> tuple[CandidateRecord, ...]:
    """Extract canonical multi-series `CandidateRecord`s from a completed backtest run."""
    if not isinstance(run_result, BacktestRunResult):
        raise TypeError(f"run_result must be BacktestRunResult, got {type(run_result).__name__}")
    target_ids = _validate_targets(targets)
    require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    quantile = _validate_quantile(target_quantile)
    bucket_uri = validate_gcs_uri(artifact_bucket_uri, "artifact_bucket_uri") if artifact_bucket_uri is not None else None
    cf = run_result.spec.subset.calendar_filter
    if run_result.spec.mode is RunMode.MONTE_CARLO or (cf is not None and not cf.is_empty):
        return ()
    by_alias = _group_canonical_slices(run_result.results, horizon_seconds, quantile)
    records: list[CandidateRecord] = []
    for cand_spec in run_result.spec.models:
        series_map = by_alias.get(cand_spec.alias, {})
        if not all(sid in series_map for sid in target_ids):
            continue
        rec = _build_candidate_record(
            run_result, cand_spec, tuple(series_map[sid] for sid in target_ids), bucket_uri, horizon_seconds, quantile,
        )
        if rec is not None:
            records.append(rec)
    return tuple(records)


def _sync_missing_artifacts(
    candidates: Sequence[CandidateRecord],
    bucket_uri: str | None,
    forecaster_store: ForecasterStore | None,
    object_store: ObjectStore | None,
) -> tuple[str, ...]:
    if not isinstance(forecaster_store, LocalForecasterStore) or object_store is None:
        return ()
    synced: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        aid = cand.artifact_id
        if aid is None or aid in seen:
            continue
        seen.add(aid)
        target_uri = cand.artifact_gcs_uri or (f"{bucket_uri}/{aid}" if bucket_uri is not None else None)
        if target_uri is None:
            continue
        local_dir = forecaster_store.artifact_dir(aid)
        if not (local_dir / "manifest.json").is_file():
            continue
        if not object_store.ls(f"{target_uri}/manifest.json"):
            object_store.rsync(local_dir, target_uri)
            synced.append(aid)
    return tuple(synced)


def _resolve_bucket_uri(artifact_bucket_uri: str | None, store: CandidateRegistryStore) -> str | None:
    if artifact_bucket_uri is not None:
        return validate_gcs_uri(artifact_bucket_uri, "artifact_bucket_uri")
    return store.artifact_bucket_uri if isinstance(store, GcsCandidateRegistryStore) else None


def publish_candidates(
    run_result: BacktestRunResult, store: CandidateRegistryStore, clock: Clock, *,
    artifact_bucket_uri: str | None = None, forecaster_store: ForecasterStore | None = None,
    object_store: ObjectStore | None = None, targets: Sequence[CanonicalSeriesTarget] = CANONICAL_BENCHMARK_TARGETS,
) -> CandidatePublishSummary:
    """Extract canonical candidates, sync missing local artifacts, and upsert into `store`."""
    if not isinstance(store, CandidateRegistryStore):
        raise TypeError(f"store must implement CandidateRegistryStore, got {type(store).__name__}")
    if not isinstance(clock, Clock):
        raise TypeError(f"clock must implement Clock, got {type(clock).__name__}")
    effective_bucket = _resolve_bucket_uri(artifact_bucket_uri, store)
    candidates = extract_canonical_candidates(run_result, artifact_bucket_uri=effective_bucket, targets=targets)
    if not candidates:
        return CandidatePublishSummary(0, 0, 0, skipped=True, skip_reason="no_canonical_candidates")
    # Sync missing local artifacts to GCS before advertising them in candidates.json.
    synced = _sync_missing_artifacts(candidates, effective_bucket, forecaster_store, object_store)
    base = store.load() or CandidateRegistry()
    updated = base.upsert(candidates, updated_at_utc=to_epoch_utc(clock.now_utc()))
    registry_uri = store.save(updated)
    return CandidatePublishSummary(len(candidates), len(candidates), len(updated.candidates), synced, registry_uri)
