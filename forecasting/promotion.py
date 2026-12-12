"""Candidate ranking, guardrails, verified artifact sync, and auto-promotion engine.

User docs:
    Call `evaluate_candidates(registry, forecaster_registry, now_utc=...)` to
    rank canonical candidates against `PromotionPolicy`, and
    `promote_best_forecaster(...)` to safely sync any winning GCS artifact and
    append a Pacific-weekend transition via `switch_active_forecaster`.

Maintainer docs:
    Depends only on `forecast_common`, `forecast_data`, and core `forecasting`
    modules (zero SQLite/DuckDB/backtesting imports). Every check fails closed:
    non-weekend mutations, corrupt artifacts, and backdating raise before
    touching live models or the schedule store.
"""
from __future__ import annotations

import pathlib
import shutil
import tempfile
from dataclasses import dataclass
from enum import Enum

from forecast_common.files import swap_directory_atomic
from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import ObjectStore
from forecasting.artifact_store import LocalForecasterStore
from forecasting.base import ForecasterStore
from forecasting.boundaries import (
    ActiveForecasterEntry,
    CandidateRecord,
    CandidateRegistry,
    validate_gcs_uri,
)
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    CanonicalSeriesTarget,
    format_pacific_iso,
)
from forecasting.models import require_aligned_span, require_quantile
from forecasting.registry import ForecasterRegistry


class PromotionOutcome(str, Enum):
    """Structured outcome emitted by `promote_best_forecaster`."""

    PROMOTED = "promoted"
    DRY_RUN_WOULD_PROMOTE = "dry_run_would_promote"
    NO_REGISTRY = "no_registry"
    NO_ELIGIBLE_CANDIDATES = "no_eligible_candidates"
    ALREADY_ACTIVE = "already_active"
    BELOW_IMPROVEMENT_MARGIN = "below_improvement_margin"


@dataclass(frozen=True)
class PromotionPolicy:
    """Guardrails controlling candidate eligibility and hysteresis margin."""

    targets: tuple[CanonicalSeriesTarget, ...] = CANONICAL_BENCHMARK_TARGETS
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS
    target_quantile: float = CANONICAL_TARGET_QUANTILE
    max_abstention_rate_pct: float = 5.0
    min_evaluated_slots: int = 288
    min_relative_improvement: float = 0.01
    max_candidate_age_seconds: int | None = 30 * 86400

    def __post_init__(self) -> None:
        if not self.targets or not all(isinstance(t, CanonicalSeriesTarget) for t in self.targets):
            raise ValueError("targets must be a non-empty tuple of CanonicalSeriesTarget")
        if len({t.series_id for t in self.targets}) != len(self.targets):
            raise ValueError("targets must have unique series_id values")
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        object.__setattr__(self, "target_quantile", require_quantile(self.target_quantile))
        max_abs = require_finite_float(self.max_abstention_rate_pct, "max_abstention_rate_pct")
        if not (0.0 <= max_abs <= 100.0):
            raise ValueError(f"max_abstention_rate_pct must be in [0, 100], got {max_abs!r}")
        object.__setattr__(self, "max_abstention_rate_pct", max_abs)
        require_pos_int(self.min_evaluated_slots, "min_evaluated_slots")
        min_imp = require_finite_float(self.min_relative_improvement, "min_relative_improvement")
        if not (0.0 <= min_imp < 1.0):
            raise ValueError(f"min_relative_improvement must be in [0, 1), got {min_imp!r}")
        object.__setattr__(self, "min_relative_improvement", min_imp)
        if self.max_candidate_age_seconds is not None:
            require_pos_int(self.max_candidate_age_seconds, "max_candidate_age_seconds")

    @property
    def required_series_ids(self) -> tuple[str, ...]:
        return tuple(target.series_id for target in self.targets)


@dataclass(frozen=True)
class CandidateEvaluation:
    """Eligibility verdict and equal-weighted score for one candidate record."""

    candidate: CandidateRecord
    eligible: bool
    mean_normalized_pinball_pct: float | None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "forecasterId": self.candidate.forecaster_id,
            "modelName": self.candidate.model_name,
            "modelVersion": self.candidate.model_version,
            "params": self.candidate.params_dict,
            "artifactId": self.candidate.artifact_id,
            "evaluatedAtUtc": self.candidate.evaluated_at_utc,
            "eligible": self.eligible,
            "meanNormalizedPinballPct": self.mean_normalized_pinball_pct,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class PromotionDecision:
    """Complete audit record returned by `promote_best_forecaster`."""

    outcome: PromotionOutcome
    evaluated_at_utc: int
    active_before: ActiveForecasterEntry | None
    winner: CandidateEvaluation | None
    promoted_entry: ActiveForecasterEntry | None
    relative_improvement: float | None
    effective_from_utc: int | None
    evaluations: tuple[CandidateEvaluation, ...]
    synced_artifact_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        rel_pct = None if self.relative_improvement is None else round(self.relative_improvement * 100.0, 4)
        return {
            "outcome": self.outcome.value,
            "evaluatedAtUtc": self.evaluated_at_utc,
            "activeBefore": None if self.active_before is None else self.active_before.to_dict(),
            "winner": None if self.winner is None else self.winner.to_dict(),
            "promotedEntry": None if self.promoted_entry is None else self.promoted_entry.to_dict(),
            "relativeImprovementPct": rel_pct,
            "effectiveFromUtc": self.effective_from_utc,
            "effectiveFromPacific": None if self.effective_from_utc is None else format_pacific_iso(self.effective_from_utc),
            "syncedArtifactId": self.synced_artifact_id,
            "evaluations": [e.to_dict() for e in self.evaluations],
        }


def _check_series_scores(cand: CandidateRecord, policy: PromotionPolicy) -> list[str]:
    reasons: list[str] = []
    by_series = cand.scores_by_series
    for sid in policy.required_series_ids:
        score = by_series.get(sid)
        if score is None:
            reasons.append(f"missing series {sid}")
            continue
        if score.evaluated_slots < policy.min_evaluated_slots:
            reasons.append(f"{sid}: evaluated_slots {score.evaluated_slots} < {policy.min_evaluated_slots}")
        if score.normalized_pinball_pct is None:
            reasons.append(f"{sid}: missing normalized_pinball_pct")
        if score.abstention_rate_pct is None or score.abstention_rate_pct > policy.max_abstention_rate_pct:
            reasons.append(f"{sid}: abstention_rate_pct {score.abstention_rate_pct} > {policy.max_abstention_rate_pct}")
    return reasons


def _check_resolvability(cand: CandidateRecord, forecaster_registry: ForecasterRegistry) -> list[str]:
    if cand.artifact_id is not None:
        key = (cand.model_name, cand.model_version)
        return [] if key in forecaster_registry.codec_keys else [f"missing codec for {cand.model_name}@{cand.model_version}"]
    if cand.model_name not in forecaster_registry.names:
        return [f"model {cand.model_name!r} not registered"]
    spec = forecaster_registry.get_spec(cand.model_name)
    if spec.version != cand.model_version:
        return [f"model version mismatch: candidate={cand.model_version!r}, local={spec.version!r}"]
    try:
        forecaster_registry.create(cand.model_name, cand.params_dict)
    except (KeyError, ValueError, TypeError) as exc:
        return [f"cannot instantiate {cand.model_name!r}: {exc}"]
    return []


def _evaluate_one(
    cand: CandidateRecord, forecaster_registry: ForecasterRegistry, now_utc: int, policy: PromotionPolicy,
) -> CandidateEvaluation:
    reasons: list[str] = []
    if cand.horizon_seconds != policy.horizon_seconds:
        reasons.append(f"horizon {cand.horizon_seconds} != {policy.horizon_seconds}")
    if cand.target_quantile != policy.target_quantile:
        reasons.append(f"target_quantile {cand.target_quantile} != {policy.target_quantile}")
    if policy.max_candidate_age_seconds is not None and now_utc - cand.evaluated_at_utc > policy.max_candidate_age_seconds:
        reasons.append(f"stale evaluation (age {now_utc - cand.evaluated_at_utc}s > {policy.max_candidate_age_seconds}s)")
    reasons.extend(_check_series_scores(cand, policy))
    reasons.extend(_check_resolvability(cand, forecaster_registry))
    mean_score = cand.canonical_mean_normalized_pinball_pct(policy.required_series_ids)
    return CandidateEvaluation(cand, not reasons and mean_score is not None, mean_score, tuple(reasons))


def _eval_sort_key(ev: CandidateEvaluation) -> tuple[int, float, str, str, str, str]:
    score = ev.mean_normalized_pinball_pct if ev.eligible and ev.mean_normalized_pinball_pct is not None else float("inf")
    return (0 if ev.eligible else 1, score, ev.candidate.model_name, ev.candidate.model_version, ev.candidate.artifact_id or "", ev.candidate.forecaster_id)


def evaluate_candidates(
    registry: CandidateRegistry,
    forecaster_registry: ForecasterRegistry,
    *,
    now_utc: int,
    policy: PromotionPolicy = PromotionPolicy(),
) -> tuple[CandidateEvaluation, ...]:
    """Evaluate and deterministically rank all candidates in `registry` under `policy`."""
    ts = require_non_neg_int(now_utc, "now_utc")
    evaluated = [_evaluate_one(cand, forecaster_registry, ts, policy) for cand in registry.candidates]
    evaluated.sort(key=_eval_sort_key)
    return tuple(evaluated)


def _verify_loaded_spec(artifact_id: str, model_name: str, model_version: str, actual_name: str, actual_ver: str) -> None:
    if (actual_name, actual_ver) != (model_name, model_version):
        raise ValueError(
            f"Artifact {artifact_id!r} spec ({actual_name}@{actual_ver}) "
            f"does not match candidate ({model_name}@{model_version})"
        )


def _resolve_artifact_gcs_uri(candidate: CandidateRecord, artifact_bucket_uri: str | None) -> str:
    assert candidate.artifact_id is not None
    if candidate.artifact_gcs_uri is not None:
        return candidate.artifact_gcs_uri
    if artifact_bucket_uri is None:
        raise ValueError(f"artifact_bucket_uri is required to download artifact {candidate.artifact_id!r}")
    return f"{validate_gcs_uri(artifact_bucket_uri, 'artifact_bucket_uri')}/{candidate.artifact_id}"


def _stage_and_swap_artifact(
    candidate: CandidateRecord,
    artifact_store: LocalForecasterStore,
    forecaster_registry: ForecasterRegistry,
    object_store: ObjectStore,
    gcs_uri: str,
) -> None:
    assert candidate.artifact_id is not None
    aid = candidate.artifact_id
    artifact_store.root_dir.mkdir(parents=True, exist_ok=True)
    stage_root = pathlib.Path(tempfile.mkdtemp(prefix=".stage-sync-", dir=artifact_store.root_dir))
    try:
        stage_art = stage_root / aid
        stage_art.mkdir()
        object_store.rsync(gcs_uri, stage_art)
        loaded = LocalForecasterStore(stage_root, forecaster_registry).load(aid)
        _verify_loaded_spec(aid, candidate.model_name, candidate.model_version, loaded.manifest.model_name, loaded.manifest.model_version)
        swap_directory_atomic(stage_art, artifact_store.artifact_dir(aid), backup_prefix=".backup-sync-")
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def sync_artifact_from_gcs(
    candidate: CandidateRecord,
    artifact_store: ForecasterStore,
    forecaster_registry: ForecasterRegistry,
    *,
    object_store: ObjectStore | None = None,
    artifact_bucket_uri: str | None = None,
) -> bool:
    """Ensure `candidate.artifact_id` is verified and installed locally; returns True if synced from GCS."""
    if candidate.artifact_id is None:
        raise ValueError("sync_artifact_from_gcs requires candidate.artifact_id to be set")
    aid = candidate.artifact_id
    try:
        existing = artifact_store.load(aid)
    except KeyError:
        existing = None
    if existing is not None:
        _verify_loaded_spec(aid, candidate.model_name, candidate.model_version, existing.manifest.model_name, existing.manifest.model_version)
        return False
    if not isinstance(artifact_store, LocalForecasterStore) or object_store is None:
        raise ValueError(f"LocalForecasterStore and ObjectStore are required to sync artifact {aid!r} from GCS")
    _stage_and_swap_artifact(candidate, artifact_store, forecaster_registry, object_store, _resolve_artifact_gcs_uri(candidate, artifact_bucket_uri))
    return True

