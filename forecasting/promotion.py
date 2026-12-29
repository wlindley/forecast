from __future__ import annotations

import pathlib
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final

from forecast_common.clock import Clock
from forecast_common.files import swap_directory_atomic
from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import INTERVAL_SECONDS, ObjectStore, align_5m_floor, to_epoch_utc, validate_5m_timestamp
from forecasting.artifact_store import LocalForecasterStore
from forecasting.base import ForecasterStore
from forecasting.boundaries import (
    ActiveForecasterEntry,
    CandidateRecord,
    CandidateRegistry,
    CandidateRegistryStore,
    ForecasterScheduleStore,
    ForecastLogStore,
    geometric_mean,
    validate_gcs_uri,
)
from forecasting.canonical import (
    CANONICAL_BENCHMARK_TARGETS,
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    HORIZON_1H_SECONDS,
    HORIZON_1M_SECONDS,
    HORIZON_1W_SECONDS,
    CanonicalSeriesTarget,
    PromotionRole,
    ScheduleRuleError,
    format_pacific_iso,
    require_pacific_weekend,
)
from forecasting.models import require_aligned_span, require_quantile
from forecasting.registry import ForecasterRegistry
from forecasting.runner import ForecasterResolver, switch_active_forecaster


DEFAULT_MIN_EVALUATED_SLOTS: Final[int] = 4032
_ZERO_SCORE_FLOOR: Final[float] = 1e-6


class PromotionOutcome(str, Enum):

    PROMOTED = "promoted"
    DRY_RUN_WOULD_PROMOTE = "dry_run_would_promote"
    NO_REGISTRY = "no_registry"
    NO_ELIGIBLE_CANDIDATES = "no_eligible_candidates"
    ALREADY_ACTIVE = "already_active"
    BELOW_IMPROVEMENT_MARGIN = "below_improvement_margin"
    COOLDOWN_ACTIVE = "cooldown_active"


@dataclass(frozen=True)
class PromotionPolicy:

    targets: tuple[CanonicalSeriesTarget, ...] = CANONICAL_BENCHMARK_TARGETS
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS
    target_quantile: float = CANONICAL_TARGET_QUANTILE
    max_abstention_rate_pct: float = 5.0
    min_evaluated_slots: int = DEFAULT_MIN_EVALUATED_SLOTS
    min_relative_improvement: float = 0.01
    max_candidate_age_seconds: int | None = 30 * 86400
    switch_cooldown_seconds: int = 0

    def __post_init__(self) -> None:
        if not self.targets or not all(isinstance(t, CanonicalSeriesTarget) for t in self.targets):
            raise ValueError("targets must be a non-empty tuple of CanonicalSeriesTarget")
        if len({t.series_id for t in self.targets}) != len(self.targets):
            raise ValueError("targets must have unique series_id values")
        if not any(t.promotion_role is PromotionRole.GATING for t in self.targets):
            raise ValueError("targets must include at least one gating CanonicalSeriesTarget")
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
        require_non_neg_int(self.switch_cooldown_seconds, "switch_cooldown_seconds")

    @property
    def required_series_ids(self) -> tuple[str, ...]:
        return tuple(target.series_id for target in self.targets if target.promotion_role is PromotionRole.GATING)


def default_promotion_policy(
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
    *,
    targets: tuple[CanonicalSeriesTarget, ...] = CANONICAL_BENCHMARK_TARGETS,
) -> PromotionPolicy:
    horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    if horizon == HORIZON_1H_SECONDS:
        return PromotionPolicy(
            targets=targets, horizon_seconds=horizon, min_evaluated_slots=DEFAULT_MIN_EVALUATED_SLOTS,
            min_relative_improvement=0.01, max_candidate_age_seconds=30 * 86400, switch_cooldown_seconds=0,
        )
    if horizon == HORIZON_1W_SECONDS:
        return PromotionPolicy(
            targets=targets, horizon_seconds=horizon, min_evaluated_slots=60 * 288,
            min_relative_improvement=0.015, max_candidate_age_seconds=30 * 86400, switch_cooldown_seconds=14 * 86400,
        )
    if horizon == HORIZON_1M_SECONDS:
        return PromotionPolicy(
            targets=targets, horizon_seconds=horizon, min_evaluated_slots=180 * 288,
            min_relative_improvement=0.02, max_candidate_age_seconds=60 * 86400, switch_cooldown_seconds=30 * 86400,
        )
    return PromotionPolicy(targets=targets, horizon_seconds=horizon)


@dataclass(frozen=True)
class CandidateEvaluation:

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

    outcome: PromotionOutcome
    evaluated_at_utc: int
    active_before: ActiveForecasterEntry | None
    winner: CandidateEvaluation | None
    promoted_entry: ActiveForecasterEntry | None
    relative_improvement: float | None
    effective_from_utc: int | None
    evaluations: tuple[CandidateEvaluation, ...]
    synced_artifact_id: str | None = None
    graduated_series_ids: tuple[str, ...] = ()
    warmup_series_ids: tuple[str, ...] = ()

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
            "graduatedSeriesIds": list(self.graduated_series_ids),
            "warmupSeriesIds": list(self.warmup_series_ids),
            "evaluations": [e.to_dict() for e in self.evaluations],
        }


def _candidate_in_envelope(cand: CandidateRecord, now_utc: int, policy: PromotionPolicy) -> bool:
    if cand.horizon_seconds != policy.horizon_seconds or cand.target_quantile != policy.target_quantile:
        return False
    if policy.max_candidate_age_seconds is not None and now_utc - cand.evaluated_at_utc > policy.max_candidate_age_seconds:
        return False
    return True


def _is_warmup_graduated(
    series_id: str, candidates: Sequence[CandidateRecord], now_utc: int, policy: PromotionPolicy,
) -> bool:
    for cand in candidates:
        if not _candidate_in_envelope(cand, now_utc, policy):
            continue
        score = cand.scores_by_series.get(series_id)
        if (
            score is not None
            and score.evaluated_slots >= policy.min_evaluated_slots
            and score.normalized_pinball_pct is not None
            and score.abstention_rate_pct is not None
            and score.abstention_rate_pct <= policy.max_abstention_rate_pct
        ):
            return True
    return False


def _resolve_effective_gating_targets(
    candidates: Sequence[CandidateRecord], now_utc: int, policy: PromotionPolicy,
) -> tuple[tuple[CanonicalSeriesTarget, ...], tuple[str, ...], tuple[str, ...]]:
    effective: list[CanonicalSeriesTarget] = []
    graduated: list[str] = []
    warmup: list[str] = []
    for target in policy.targets:
        if target.promotion_role is PromotionRole.GATING:
            effective.append(target)
        elif _is_warmup_graduated(target.series_id, candidates, now_utc, policy):
            effective.append(target)
            graduated.append(target.series_id)
        else:
            warmup.append(target.series_id)
    return tuple(effective), tuple(graduated), tuple(warmup)


def _check_series_scores(
    cand: CandidateRecord, required_targets: tuple[CanonicalSeriesTarget, ...], policy: PromotionPolicy,
) -> list[str]:
    reasons: list[str] = []
    by_series = cand.scores_by_series
    for target in required_targets:
        sid = target.series_id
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


def _check_resolvability(
    cand: CandidateRecord, forecaster_registry: ForecasterRegistry, horizon_seconds: int
) -> list[str]:
    if cand.artifact_id is not None:
        key = (cand.model_name, cand.model_version)
        return [] if key in forecaster_registry.codec_keys else [f"missing codec for {cand.model_name}@{cand.model_version}"]
    if cand.model_name not in forecaster_registry.names:
        return [f"model {cand.model_name!r} not registered"]
    spec = forecaster_registry.get_spec(cand.model_name)
    if spec.version != cand.model_version:
        return [f"model version mismatch: candidate={cand.model_version!r}, local={spec.version!r}"]
    try:
        forecaster = forecaster_registry.create(cand.model_name, cand.params_dict)
    except (KeyError, ValueError, TypeError) as exc:
        return [f"cannot instantiate {cand.model_name!r}: {exc}"]
    ok, reason = forecaster.can_predict(horizon_seconds)
    return [] if ok else [f"{cand.model_name!r} cannot predict {horizon_seconds}s: {reason}"]


def _equal_series_score(cand: CandidateRecord, targets: tuple[CanonicalSeriesTarget, ...]) -> float | None:
    by_series = cand.scores_by_series
    values: list[float] = []
    for target in targets:
        score = by_series.get(target.series_id)
        if score is None or score.normalized_pinball_pct is None:
            return None
        values.append(max(score.normalized_pinball_pct, _ZERO_SCORE_FLOOR))
    return geometric_mean(values) if values else None


def _evaluate_one(
    cand: CandidateRecord,
    forecaster_registry: ForecasterRegistry,
    now_utc: int,
    policy: PromotionPolicy,
    effective_targets: tuple[CanonicalSeriesTarget, ...],
) -> CandidateEvaluation:
    reasons: list[str] = []
    if cand.horizon_seconds != policy.horizon_seconds:
        reasons.append(f"horizon {cand.horizon_seconds} != {policy.horizon_seconds}")
    if cand.target_quantile != policy.target_quantile:
        reasons.append(f"target_quantile {cand.target_quantile} != {policy.target_quantile}")
    if policy.max_candidate_age_seconds is not None and now_utc - cand.evaluated_at_utc > policy.max_candidate_age_seconds:
        reasons.append(f"stale evaluation (age {now_utc - cand.evaluated_at_utc}s > {policy.max_candidate_age_seconds}s)")
    reasons.extend(_check_series_scores(cand, effective_targets, policy))
    reasons.extend(_check_resolvability(cand, forecaster_registry, policy.horizon_seconds))
    mean_score = _equal_series_score(cand, effective_targets)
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
    ts = require_non_neg_int(now_utc, "now_utc")
    effective_targets, _, _ = _resolve_effective_gating_targets(registry.candidates, ts, policy)
    evaluated = [_evaluate_one(cand, forecaster_registry, ts, policy, effective_targets) for cand in registry.candidates]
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


def _compute_relative_improvement(
    winner: CandidateEvaluation,
    eligible: tuple[CandidateEvaluation, ...],
    active_before: ActiveForecasterEntry | None,
) -> tuple[float | None, bool]:
    if active_before is None:
        return None, False
    active_eval = next((e for e in eligible if e.candidate.forecaster_identity_key == active_before.identity_key), None)
    if active_eval is None or active_eval.mean_normalized_pinball_pct is None or winner.mean_normalized_pinball_pct is None:
        return None, False
    active_score = active_eval.mean_normalized_pinball_pct
    if active_score == 0.0:
        return 0.0, True
    return (active_score - winner.mean_normalized_pinball_pct) / active_score, False


def _resolve_effective_from_utc(
    now_utc: int,
    effective_from_utc: int | None,
    active_before: ActiveForecasterEntry | None,
    latest_origin: int | None,
) -> int:
    if effective_from_utc is not None:
        return validate_5m_timestamp(effective_from_utc)
    return max(
        align_5m_floor(now_utc) + INTERVAL_SECONDS,
        (active_before.effective_from_utc + INTERVAL_SECONDS) if active_before is not None else 0,
        (latest_origin + INTERVAL_SECONDS) if latest_origin is not None else 0,
    )


def _validate_target_before_sync(
    target_utc: int, active_before: ActiveForecasterEntry | None, latest_origin: int | None
) -> None:
    require_pacific_weekend(target_utc, "effective_from_utc")
    if active_before is not None and target_utc <= active_before.effective_from_utc:
        raise ScheduleRuleError(f"effective_from_utc ({target_utc}) must be strictly after latest ({active_before.effective_from_utc})")
    if latest_origin is not None and target_utc <= latest_origin:
        raise ScheduleRuleError(f"effective_from_utc ({target_utc}) cannot backdate across latest_origin_utc={latest_origin}")


def _promotion_reason(winner: CandidateEvaluation, rel_imp: float | None) -> str:
    score_s = f"{winner.mean_normalized_pinball_pct:.4f}%" if winner.mean_normalized_pinball_pct is not None else "n/a"
    margin_s = f", +{rel_imp * 100.0:.2f}% vs active" if rel_imp is not None else ""
    return f"Auto-promoted (geomean norm pinball {score_s}{margin_s}; run {winner.candidate.run_id})"[:240]


def _select_promotable_winner(
    evaluations: tuple[CandidateEvaluation, ...],
    active_before: ActiveForecasterEntry | None,
    policy: PromotionPolicy,
    now_utc: int,
    target_utc: int,
    graduated_ids: tuple[str, ...] = (),
    warmup_ids: tuple[str, ...] = (),
) -> tuple[CandidateEvaluation | None, float | None, PromotionDecision | None]:
    eligible = tuple(e for e in evaluations if e.eligible)
    if not eligible:
        return None, None, PromotionDecision(PromotionOutcome.NO_ELIGIBLE_CANDIDATES, now_utc, active_before, None, None, None, None, evaluations, graduated_series_ids=graduated_ids, warmup_series_ids=warmup_ids)
    winner = eligible[0]
    if active_before is not None and winner.candidate.forecaster_identity_key == active_before.identity_key:
        return None, None, PromotionDecision(PromotionOutcome.ALREADY_ACTIVE, now_utc, active_before, winner, None, 0.0, None, evaluations, graduated_series_ids=graduated_ids, warmup_series_ids=warmup_ids)
    rel_imp, active_is_zero = _compute_relative_improvement(winner, eligible, active_before)
    if active_before is not None and policy.switch_cooldown_seconds > 0:
        if target_utc - active_before.effective_from_utc < policy.switch_cooldown_seconds:
            return None, None, PromotionDecision(PromotionOutcome.COOLDOWN_ACTIVE, now_utc, active_before, winner, None, rel_imp, None, evaluations, graduated_series_ids=graduated_ids, warmup_series_ids=warmup_ids)
    if active_is_zero or (rel_imp is not None and rel_imp < policy.min_relative_improvement):
        return None, None, PromotionDecision(PromotionOutcome.BELOW_IMPROVEMENT_MARGIN, now_utc, active_before, winner, None, rel_imp, None, evaluations, graduated_series_ids=graduated_ids, warmup_series_ids=warmup_ids)
    return winner, rel_imp, None


def _apply_promotion(
    winner: CandidateEvaluation,
    rel_imp: float | None,
    target_utc: int,
    now_utc: int,
    horizon_seconds: int,
    schedule_store: ForecasterScheduleStore,
    forecast_log: ForecastLogStore,
    forecaster_registry: ForecasterRegistry,
    artifact_store: ForecasterStore,
    object_store: ObjectStore | None,
    artifact_bucket_uri: str | None,
) -> tuple[ActiveForecasterEntry, str | None]:
    synced_id: str | None = None
    if winner.candidate.artifact_id is not None:
        if sync_artifact_from_gcs(winner.candidate, artifact_store, forecaster_registry, object_store=object_store, artifact_bucket_uri=artifact_bucket_uri):
            synced_id = winner.candidate.artifact_id
    entry = ActiveForecasterEntry(
        effective_from_utc=target_utc, forecaster_id=winner.candidate.forecaster_id,
        model_name=winner.candidate.model_name, model_version=winner.candidate.model_version,
        params=winner.candidate.params, artifact_id=winner.candidate.artifact_id,
        recorded_at_utc=now_utc, reason=_promotion_reason(winner, rel_imp),
        horizon_seconds=horizon_seconds,
    )
    appended = switch_active_forecaster(schedule_store, forecast_log, ForecasterResolver(forecaster_registry, artifact_store), entry)
    return appended, synced_id


def _evaluate_with_graduation(
    registry: CandidateRegistry,
    forecaster_registry: ForecasterRegistry,
    now_utc: int,
    policy: PromotionPolicy,
) -> tuple[tuple[CandidateEvaluation, ...], tuple[str, ...], tuple[str, ...]]:
    effective_targets, graduated_ids, warmup_ids = _resolve_effective_gating_targets(registry.candidates, now_utc, policy)
    evaluations = tuple(sorted(
        (_evaluate_one(cand, forecaster_registry, now_utc, policy, effective_targets) for cand in registry.candidates),
        key=_eval_sort_key,
    ))
    return evaluations, graduated_ids, warmup_ids


def promote_best_forecaster(
    candidate_store: CandidateRegistryStore, schedule_store: ForecasterScheduleStore,
    forecast_log: ForecastLogStore, forecaster_registry: ForecasterRegistry,
    artifact_store: ForecasterStore, clock: Clock, *,
    policy: PromotionPolicy = PromotionPolicy(), object_store: ObjectStore | None = None,
    artifact_bucket_uri: str | None = None, effective_from_utc: int | None = None, dry_run: bool = False,
) -> PromotionDecision:
    now_utc = to_epoch_utc(clock.now_utc())
    active_before = schedule_store.latest(horizon_seconds=policy.horizon_seconds)
    registry = candidate_store.load()
    if registry is None:
        warmup_ids = tuple(t.series_id for t in policy.targets if t.promotion_role is PromotionRole.WARMUP)
        return PromotionDecision(PromotionOutcome.NO_REGISTRY, now_utc, active_before, None, None, None, None, (), warmup_series_ids=warmup_ids)
    evaluations, graduated_ids, warmup_ids = _evaluate_with_graduation(registry, forecaster_registry, now_utc, policy)
    latest_origin = forecast_log.latest_origin_utc(horizon_seconds=policy.horizon_seconds)
    target_utc = _resolve_effective_from_utc(now_utc, effective_from_utc, active_before, latest_origin)
    winner, rel_imp, noop = _select_promotable_winner(evaluations, active_before, policy, now_utc, target_utc, graduated_ids, warmup_ids)
    if noop is not None or winner is None:
        assert noop is not None
        return noop
    if dry_run:
        return PromotionDecision(PromotionOutcome.DRY_RUN_WOULD_PROMOTE, now_utc, active_before, winner, None, rel_imp, target_utc, evaluations, graduated_series_ids=graduated_ids, warmup_series_ids=warmup_ids)
    _validate_target_before_sync(target_utc, active_before, latest_origin)
    appended, synced_id = _apply_promotion(
        winner, rel_imp, target_utc, now_utc, policy.horizon_seconds, schedule_store, forecast_log,
        forecaster_registry, artifact_store, object_store, artifact_bucket_uri,
    )
    return PromotionDecision(PromotionOutcome.PROMOTED, now_utc, active_before, winner, appended, rel_imp, target_utc, evaluations, synced_id, graduated_ids, warmup_ids)
