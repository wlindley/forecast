from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
import inspect
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any

from forecast_common.subprocess_util import RunCommand, format_process_error
from forecast_common.validation import require_finite_float, require_non_empty_str
from forecast_data import validate_5m_timestamp
from forecasting import (
    CANONICAL_HORIZON_SECONDS,
    CANONICAL_TARGET_QUANTILE,
    CandidateRecord,
    CandidateRegistry,
    ComputeTier,
    ForecasterRegistry,
    ForecasterSpec,
    require_aligned_span,
)

from backtesting.specs import ModelCandidateSpec, ModelKind, RunMode

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
_ALLOWED_REASONS = frozenset({
    "missing_from_candidates",
    "window_mismatch",
    "source_modified",
    "shared_source_modified",
})
_RUNTIME_PACKAGE_PREFIXES = ("forecasting/", "backtesting/", "forecast_data/", "forecast_common/")
_IGNORED_RUNTIME_FILES = frozenset({
    "forecasting/__init__.py",
    "forecasting/__main__.py",
    "forecasting/_horizon_cli.py",
    "forecasting/artifact_store.py",
    "forecasting/baselines/__init__.py",
    "forecasting/boundaries/__init__.py",
    "forecasting/boundaries/stores.py",
    "forecasting/candidate_store.py",
    "forecasting/cli.py",
    "forecasting/forecast_log.py",
    "forecasting/promotion.py",
    "forecasting/runner.py",
    "forecasting/schedule_store.py",
    "forecasting/snapshot.py",
    "forecasting/sqlite_schema.py",
})
_BASELINE_HELPER_PREFIX_MODELS: dict[str, tuple[str, ...]] = {
    "_chronos2_": ("chronos2_small", "calibrated_chronos"),
    "_chronos3_": ("chronos3_tiny", "calibrated_chronos3", "temporal_hier_chronos"),
    "_chronos_": (
        "chronos2_small",
        "chronos3_tiny",
        "calibrated_chronos",
        "calibrated_chronos3",
        "temporal_hier_chronos",
    ),
    "_evt_": ("evt_pot_residual",),
    "_hedge_": ("pinball_hedge_ensemble",),
}

__all__ = [
    "IncrementalPlan",
    "SelectedModelReason",
    "collect_changed_files",
    "format_incremental_skip_markdown",
    "plan_incremental_run",
    "resolve_model_source_path",
    "resolve_pinned_window",
]


@dataclass(frozen=True)
class SelectedModelReason:

    spec: ModelCandidateSpec
    model_version: str
    reasons: tuple[str, ...]
    source_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ModelCandidateSpec):
            raise TypeError(f"spec must be ModelCandidateSpec, got {type(self.spec).__name__}")
        require_non_empty_str(self.model_version, "model_version", trimmed=True)
        if not isinstance(self.reasons, tuple) or not self.reasons:
            raise ValueError("reasons must be a non-empty tuple of selection reason strings")
        unknown = [r for r in self.reasons if r not in _ALLOWED_REASONS]
        if unknown:
            raise ValueError(f"Unknown selection reasons: {unknown!r}")
        if self.source_path is not None:
            require_non_empty_str(self.source_path, "source_path", trimmed=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.spec.alias,
            "name": self.spec.name,
            "kind": self.spec.kind.value,
            "model_version": self.model_version,
            "reasons": list(self.reasons),
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, data: Any) -> SelectedModelReason:
        if not isinstance(data, dict):
            raise ValueError(f"SelectedModelReason must be a mapping, got {type(data).__name__}")
        spec = ModelCandidateSpec(data["alias"], data["name"], ModelKind(data["kind"]))
        raw_reasons = data["reasons"]
        if not isinstance(raw_reasons, list):
            raise ValueError("reasons must be a list")
        return cls(spec, data["model_version"], tuple(raw_reasons), data.get("source_path"))


@dataclass(frozen=True)
class IncrementalPlan:

    mode: RunMode
    selected: tuple[SelectedModelReason, ...]
    skipped_models: tuple[str, ...]
    pinned_start_utc: int | None
    pinned_end_utc: int | None
    changed_files: tuple[str, ...] = ()
    incompatible_models: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.mode, RunMode) or self.mode is RunMode.MONTE_CARLO:
            raise ValueError(f"IncrementalPlan requires verify or train_and_verify mode, got {self.mode!r}")
        if (self.pinned_start_utc is None) != (self.pinned_end_utc is None):
            raise ValueError("pinned_start_utc and pinned_end_utc must both be set or both be None")
        if self.pinned_start_utc is not None and self.pinned_end_utc is not None:
            if validate_5m_timestamp(self.pinned_start_utc) >= validate_5m_timestamp(self.pinned_end_utc):
                raise ValueError("pinned_start_utc must be strictly before pinned_end_utc")

    @property
    def is_empty(self) -> bool:
        return not self.selected

    @property
    def model_specs(self) -> tuple[ModelCandidateSpec, ...]:
        return tuple(item.spec for item in self.selected)

    @property
    def pinned_window(self) -> tuple[int, int] | None:
        if self.pinned_start_utc is None or self.pinned_end_utc is None:
            return None
        return (self.pinned_start_utc, self.pinned_end_utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "selected": [item.to_dict() for item in self.selected],
            "skipped_models": list(self.skipped_models),
            "pinned_start_utc": self.pinned_start_utc,
            "pinned_end_utc": self.pinned_end_utc,
            "changed_files": list(self.changed_files),
            "incompatible_models": [{"name": n, "reason": r} for n, r in self.incompatible_models],
        }

    @classmethod
    def from_dict(cls, data: Any) -> IncrementalPlan:
        if not isinstance(data, dict):
            raise ValueError(f"IncrementalPlan must be a mapping, got {type(data).__name__}")
        raw_sel, raw_skip, raw_ch = data["selected"], data["skipped_models"], data.get("changed_files", ())
        raw_incompat = data.get("incompatible_models", ())
        if not isinstance(raw_sel, list) or not isinstance(raw_skip, list) or not isinstance(raw_ch, (list, tuple)):
            raise ValueError("Invalid IncrementalPlan list fields")
        if not isinstance(raw_incompat, (list, tuple)):
            raise ValueError("Invalid IncrementalPlan incompatible_models field")
        incompat = tuple((str(item["name"]), str(item["reason"])) for item in raw_incompat)
        return cls(
            mode=RunMode(data["mode"]),
            selected=tuple(SelectedModelReason.from_dict(item) for item in raw_sel),
            skipped_models=tuple(raw_skip),
            pinned_start_utc=data["pinned_start_utc"],
            pinned_end_utc=data["pinned_end_utc"],
            changed_files=tuple(raw_ch),
            incompatible_models=incompat,
        )


def _normalize_rel_path(raw: str) -> str:
    return PurePosixPath(raw.strip().replace("\\", "/")).as_posix()


def _validate_diff_range(diff_range: object) -> str:
    text = require_non_empty_str(diff_range, "diff_range", trimmed=True)
    if text.startswith("-") or any(ch.isspace() or ch == "\x00" for ch in text):
        raise ValueError(f"Invalid git diff range: {diff_range!r}")
    return text


def collect_changed_files(
    repo_root: Path,
    diff_range: str,
    *,
    run_cmd: RunCommand = subprocess.run,
) -> frozenset[str]:
    if not isinstance(repo_root, Path):
        raise TypeError(f"repo_root must be Path, got {type(repo_root).__name__}")
    rev = _validate_diff_range(diff_range)
    proc = run_cmd(
        ["git", "-C", str(repo_root), "diff", "--name-only", rev],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff --name-only {rev} failed: {format_process_error(proc)}")
    return frozenset(_normalize_rel_path(line) for line in proc.stdout.splitlines() if line.strip())


def resolve_model_source_path(
    registry: ForecasterRegistry,
    name: str,
    kind: ModelKind,
    repo_root: Path,
) -> str | None:
    instance: object = registry.create_trainable(name) if kind is ModelKind.TRAINABLE else registry.create(name)
    try:
        src = inspect.getsourcefile(type(instance)) or inspect.getfile(type(instance))
    except (TypeError, OSError):
        return None
    try:
        return Path(src).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return None


def _matches_slice_config(
    cand: CandidateRecord,
    required_series: tuple[str, ...],
    horizon_seconds: int,
    target_quantile: float,
) -> bool:
    if cand.horizon_seconds != horizon_seconds or cand.target_quantile != target_quantile:
        return False
    return all(sid in cand.scores_by_series for sid in required_series)


def _validate_slice_inputs(
    series_ids: Sequence[str], horizon_seconds: int, target_quantile: float,
) -> tuple[tuple[str, ...], int, float]:
    ids = tuple(require_non_empty_str(s, "series_id", trimmed=True) for s in series_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("series_ids must be a non-empty sequence of unique non-empty strings")
    horizon = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    q = require_finite_float(target_quantile, "target_quantile")
    if not (0.0 < q < 1.0):
        raise ValueError(f"target_quantile must be strictly in (0, 1), got {q!r}")
    return ids, horizon, q


def resolve_pinned_window(
    candidate_registry: CandidateRegistry | None,
    *,
    series_ids: Sequence[str],
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
    target_quantile: float = CANONICAL_TARGET_QUANTILE,
) -> tuple[int, int] | None:
    if candidate_registry is not None and not isinstance(candidate_registry, CandidateRegistry):
        raise TypeError(f"candidate_registry must be CandidateRegistry or None, got {type(candidate_registry).__name__}")
    req_ids, horizon, q = _validate_slice_inputs(series_ids, horizon_seconds, target_quantile)
    if candidate_registry is None:
        return None
    matching = [c for c in candidate_registry.candidates if _matches_slice_config(c, req_ids, horizon, q)]
    if not matching:
        return None
    latest = max(matching, key=lambda c: (c.subset_end_utc, c.evaluated_at_utc, c.subset_start_utc))
    return (latest.subset_start_utc, latest.subset_end_utc)


def _matches_model_kind(cand: CandidateRecord, kind: ModelKind) -> bool:
    if kind is ModelKind.DIRECT:
        return cand.artifact_id is None and cand.params == ()
    return cand.artifact_id is not None and cand.params == ()


def _covered_model_keys(
    candidate_registry: CandidateRegistry | None,
    kind: ModelKind,
    req_ids: tuple[str, ...],
    horizon: int,
    quantile: float,
    pinned: tuple[int, int] | None,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    any_window: set[tuple[str, str]] = set()
    pinned_window: set[tuple[str, str]] = set()
    if candidate_registry is None:
        return any_window, pinned_window
    for cand in candidate_registry.candidates:
        if not (_matches_model_kind(cand, kind) and _matches_slice_config(cand, req_ids, horizon, quantile)):
            continue
        key = (cand.model_name, cand.model_version)
        any_window.add(key)
        if pinned is None or (cand.subset_start_utc, cand.subset_end_utc) == pinned:
            pinned_window.add(key)
    return any_window, pinned_window


@dataclass(frozen=True)
class _ModelOwnershipIndex:

    by_src: dict[str, set[tuple[ModelKind, str]]]
    by_dir_stem: dict[tuple[str, str], set[tuple[ModelKind, str]]]
    by_name: dict[str, set[tuple[ModelKind, str]]]
    tier_by_key: dict[tuple[ModelKind, str], ComputeTier]
    src_by_key: dict[tuple[ModelKind, str], str | None]


@dataclass(frozen=True)
class _ChangeImpact:

    direct_models: frozenset[str]
    fast_cascade: bool
    shared_all: bool
    source_by_model: dict[str, str | None]


def _build_ownership_index(reg: ForecasterRegistry, root: Path) -> _ModelOwnershipIndex:
    by_src: dict[str, set[tuple[ModelKind, str]]] = {}
    by_dir_stem: dict[tuple[str, str], set[tuple[ModelKind, str]]] = {}
    by_name: dict[str, set[tuple[ModelKind, str]]] = {}
    tier_by_key: dict[tuple[ModelKind, str], ComputeTier] = {}
    src_by_key: dict[tuple[ModelKind, str], str | None] = {}
    for model_kind, specs in ((ModelKind.DIRECT, reg.specs), (ModelKind.TRAINABLE, reg.trainable_specs)):
        for spec in specs:
            key = (model_kind, spec.name)
            src = resolve_model_source_path(reg, spec.name, model_kind, root)
            tier_by_key[key] = spec.compute_tier
            src_by_key[key] = src
            by_name.setdefault(spec.name, set()).add(key)
            if src is None:
                continue
            by_src.setdefault(src, set()).add(key)
            posix = PurePosixPath(src)
            if posix.suffix == ".py" and not posix.stem.startswith("_"):
                by_dir_stem.setdefault((posix.parent.as_posix(), posix.stem), set()).add(key)
    return _ModelOwnershipIndex(by_src, by_dir_stem, by_name, tier_by_key, src_by_key)


def _match_private_helper(path: str, index: _ModelOwnershipIndex) -> set[tuple[ModelKind, str]]:
    posix = PurePosixPath(path)
    filename = posix.name
    if not filename.endswith(".py") or not filename.startswith("_") or filename.startswith("__"):
        return set()
    parent = posix.parent.as_posix()
    if parent == "forecasting/baselines":
        for prefix, model_names in _BASELINE_HELPER_PREFIX_MODELS.items():
            if filename.startswith(prefix):
                matched = {key for name in model_names for key in index.by_name.get(name, ())}
                if matched:
                    return matched
    matches = [
        keys for (p_dir, stem), keys in index.by_dir_stem.items()
        if p_dir == parent and filename.startswith(f"_{stem}_")
    ]
    return set(matches[0]) if len(matches) == 1 else set()


def _is_ignored_changed_path(path: str) -> bool:
    if not path.endswith(".py"):
        return True
    if not path.startswith(_RUNTIME_PACKAGE_PREFIXES):
        return True
    return "/tests/" in f"/{path}" or path in _IGNORED_RUNTIME_FILES


def _classify_changed_files(
    reg: ForecasterRegistry, kind: ModelKind, changed_set: frozenset[str], root: Path,
) -> _ChangeImpact:
    if not changed_set:
        return _ChangeImpact(frozenset(), False, False, {})
    index = _build_ownership_index(reg, root)
    directly_modified: set[tuple[ModelKind, str]] = set()
    shared_all = False
    for path in changed_set:
        matched = index.by_src.get(path) or _match_private_helper(path, index)
        if matched:
            directly_modified.update(matched)
        elif not _is_ignored_changed_path(path):
            shared_all = True
    direct_models = frozenset(name for k, name in directly_modified if k is kind)
    fast_cascade = any(index.tier_by_key[key] is ComputeTier.FAST for key in directly_modified if key[0] is kind)
    source_by_model = {name: src for (k, name), src in index.src_by_key.items() if k is kind}
    return _ChangeImpact(direct_models, fast_cascade, shared_all, source_by_model)


def _select_model_if_needed(
    spec: ForecasterSpec,
    kind: ModelKind,
    *,
    any_cov: set[tuple[str, str]],
    pin_cov: set[tuple[str, str]],
    impact: _ChangeImpact,
) -> SelectedModelReason | None:
    key = (spec.name, spec.version)
    reasons: list[str] = []
    if key not in any_cov:
        reasons.append("missing_from_candidates")
    elif key not in pin_cov:
        reasons.append("window_mismatch")
    is_direct = spec.name in impact.direct_models
    if is_direct:
        reasons.append("source_modified")
    if impact.shared_all or (impact.fast_cascade and spec.compute_tier is ComputeTier.FAST and not is_direct):
        reasons.append("shared_source_modified")
    if not reasons:
        return None
    src = impact.source_by_model.get(spec.name)
    return SelectedModelReason(ModelCandidateSpec(spec.name, spec.name, kind), spec.version, tuple(reasons), src)


def _validate_plan_inputs(
    mode: object, forecaster_registry: object, series_ids: Sequence[str],
    horizon_seconds: int, target_quantile: float,
) -> tuple[RunMode, ForecasterRegistry, tuple[str, ...], int, float]:
    if not isinstance(mode, RunMode):
        raise TypeError(f"mode must be RunMode, got {type(mode).__name__}")
    if mode is RunMode.MONTE_CARLO:
        raise ValueError("--models changed is not supported in monte_carlo mode")
    if not isinstance(forecaster_registry, ForecasterRegistry):
        raise TypeError(f"forecaster_registry must be ForecasterRegistry, got {type(forecaster_registry).__name__}")
    req_ids, horizon, q = _validate_slice_inputs(series_ids, horizon_seconds, target_quantile)
    return mode, forecaster_registry, req_ids, horizon, q


def _check_model_horizon(reg: ForecasterRegistry, name: str, kind: ModelKind, horizon: int) -> tuple[bool, str | None]:
    if kind is ModelKind.TRAINABLE:
        return reg.create_trainable(name).can_predict(horizon)
    return reg.create(name).can_predict(horizon)


def _partition_incremental_models(
    reg: ForecasterRegistry, kind: ModelKind, horizon: int, *,
    any_cov: set[tuple[str, str]], pin_cov: set[tuple[str, str]], changed_set: frozenset[str], root: Path,
) -> tuple[tuple[SelectedModelReason, ...], tuple[str, ...], tuple[tuple[str, str], ...]]:
    specs = reg.trainable_specs if kind is ModelKind.TRAINABLE else reg.specs
    impact = _classify_changed_files(reg, kind, changed_set, root)
    selected: list[SelectedModelReason] = []
    skipped: list[str] = []
    incompatible: list[tuple[str, str]] = []
    for spec in specs:
        ok, reason = _check_model_horizon(reg, spec.name, kind, horizon)
        if not ok:
            incompatible.append((spec.name, reason or "incompatible horizon"))
            continue
        picked = _select_model_if_needed(spec, kind, any_cov=any_cov, pin_cov=pin_cov, impact=impact)
        (selected.append(picked) if picked is not None else skipped.append(spec.name))
    return tuple(selected), tuple(skipped), tuple(incompatible)


def plan_incremental_run(
    mode: RunMode, forecaster_registry: ForecasterRegistry, candidate_registry: CandidateRegistry | None, *,
    series_ids: Sequence[str], horizon_seconds: int = CANONICAL_HORIZON_SECONDS,
    target_quantile: float = CANONICAL_TARGET_QUANTILE, changed_files: Collection[str] = (),
    repo_root: Path | None = None,
) -> IncrementalPlan:
    valid_mode, reg, req_ids, horizon, q = _validate_plan_inputs(
        mode, forecaster_registry, series_ids, horizon_seconds, target_quantile,
    )
    root = _DEFAULT_REPO_ROOT if repo_root is None else repo_root
    changed_set = frozenset(_normalize_rel_path(p) for p in changed_files if p.strip())
    pinned = resolve_pinned_window(candidate_registry, series_ids=req_ids, horizon_seconds=horizon, target_quantile=q)
    kind = ModelKind.TRAINABLE if valid_mode is RunMode.TRAIN_AND_VERIFY else ModelKind.DIRECT
    any_cov, pin_cov = _covered_model_keys(candidate_registry, kind, req_ids, horizon, q, pinned)
    selected, skipped, incompatible = _partition_incremental_models(
        reg, kind, horizon, any_cov=any_cov, pin_cov=pin_cov, changed_set=changed_set, root=root,
    )
    return IncrementalPlan(
        valid_mode, selected, skipped,
        None if pinned is None else pinned[0], None if pinned is None else pinned[1],
        tuple(sorted(changed_set)), incompatible,
    )


def format_incremental_skip_markdown(plan: IncrementalPlan) -> str:
    if not isinstance(plan, IncrementalPlan):
        raise TypeError(f"plan must be IncrementalPlan, got {type(plan).__name__}")
    skipped_str = ", ".join(f"`{name}`" for name in plan.skipped_models) if plan.skipped_models else "(none registered)"
    lines = [
        f"### Incremental Backtest Skipped (`{plan.mode.value}`)",
        "",
        f"No forecaster models required evaluation. Already up-to-date: {skipped_str}.",
    ]
    if plan.incompatible_models:
        incompat_str = ", ".join(f"`{n}` ({r})" for n, r in plan.incompatible_models)
        lines.append(f"Skipped (incompatible with horizon): {incompat_str}.")
    if plan.changed_files:
        preview = ", ".join(f"`{p}`" for p in plan.changed_files[:10])
        more = f" (+{len(plan.changed_files) - 10} more)" if len(plan.changed_files) > 10 else ""
        lines.append(f"Changed files checked: {preview}{more}.")
    return "\n".join(lines) + "\n"
