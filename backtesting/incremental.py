"""Incremental model selection and canonical window pinning for automated backtests.

User docs:
    Call `collect_changed_files(repo_root, diff_range)` and
    `resolve_model_source_path(registry, name, kind, repo_root)` to map git
    diffs onto registered forecaster modules, and construct validated
    `SelectedModelReason` / `IncrementalPlan` records.

Maintainer docs:
    Sits just above `backtesting.specs` in the strict one-way `backtesting` DAG
    (depends only on stdlib, `forecast_common`, `forecast_data`, public
    `forecasting`, and `backtesting.specs`). External git invocations are
    injected via `forecast_common.subprocess_util.RunCommand` and fail closed
    on non-zero exit codes.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any

from forecast_common.subprocess_util import RunCommand, format_process_error
from forecast_common.validation import require_non_empty_str
from forecast_data import validate_5m_timestamp
from forecasting import ForecasterRegistry

from backtesting.specs import ModelCandidateSpec, ModelKind, RunMode

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
_ALLOWED_REASONS = frozenset({"missing_from_candidates", "window_mismatch", "source_modified"})

__all__ = [
    "IncrementalPlan",
    "SelectedModelReason",
    "collect_changed_files",
    "resolve_model_source_path",
]


@dataclass(frozen=True)
class SelectedModelReason:
    """One model selected for an incremental backtest run with audit reasons."""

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


@dataclass(frozen=True)
class IncrementalPlan:
    """Immutable selection and window-pinning plan for `--models changed`."""

    mode: RunMode
    selected: tuple[SelectedModelReason, ...]
    skipped_models: tuple[str, ...]
    pinned_start_utc: int | None
    pinned_end_utc: int | None
    changed_files: tuple[str, ...] = ()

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
        }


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
    """Return normalized repo-relative paths modified across `diff_range`."""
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
    """Resolve a registered model's repo-relative Python source file path, or `None` if external."""
    instance: object = registry.create_trainable(name) if kind is ModelKind.TRAINABLE else registry.create(name)
    try:
        src = inspect.getsourcefile(type(instance)) or inspect.getfile(type(instance))
    except (TypeError, OSError):
        return None
    try:
        return Path(src).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return None
