"""Site bundle builder (`SiteBuilder`) orchestrating collectors and atomic writes.

User docs:
    Run `SiteBuilder(registry, history_store, clock, git_reader).build(config)`
    to collect all registered sections, append history points, and emit atomic
    `data/manifest.json` + `data/sections/<id>.json` files. Re-exports
    `validate_bundle` and `ValidationError` from `status_page.validator`.

Maintainer docs:
    Depends on `status_page.boundaries.{clock,git}`, `status_page.codecs`,
    `status_page.collectors.base`, `status_page.history_store`,
    `status_page.models`, `status_page.registry`, and `status_page.validator`.
    `SiteBuilder` is the sole writer of both `HistoryStore` and `out_dir`.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

from status_page.boundaries.clock import Clock
from status_page.boundaries.git import GitReader
from status_page.codecs import canonical_json, require_non_empty_str, require_utc
from status_page.collectors.base import CollectionContext, CollectionResult, SectionCollector
from status_page.history_store import HistoryStore, atomic_write_text
from status_page.models import HistoryPoint, SectionSnapshot, SectionStatus, SiteManifest
from status_page.registry import CollectorRegistry
from status_page.validator import MANIFEST_REL_PATH, ValidationError, validate_bundle

__all__ = (
    "BuildConfig", "BuildError", "BuildResult", "MANIFEST_REL_PATH",
    "SiteBuilder", "ValidationError", "validate_bundle",
)


class BuildError(RuntimeError):
    """Raised when a strict build fails during collection or persistence."""


@dataclass(frozen=True)
class BuildConfig:
    """Immutable configuration for one `SiteBuilder.build(...)` invocation."""

    repo_dir: Path
    out_dir: Path
    trigger: str = "manual"
    app_version: str = "dev"
    strict: bool = False
    write_history: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo_dir", Path(self.repo_dir))
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        require_non_empty_str(self.trigger, "trigger")
        require_non_empty_str(self.app_version, "app_version")


@dataclass(frozen=True)
class BuildResult:
    """Immutable summary of artifacts emitted by `SiteBuilder.build(...)`."""

    manifest: SiteManifest
    snapshots: tuple[SectionSnapshot, ...]
    manifest_path: Path
    section_paths: tuple[Path, ...]
    collector_errors: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "collector_errors", MappingProxyType(dict(self.collector_errors)))


class SiteBuilder:
    """Orchestrates collectors, history updates, and atomic JSON emission."""

    def __init__(
        self, registry: CollectorRegistry, history_store: HistoryStore,
        clock: Clock, git_reader: GitReader,
    ) -> None:
        self._registry = registry
        self._history_store = history_store
        self._clock = clock
        self._git_reader = git_reader

    def build(self, config: BuildConfig) -> BuildResult:
        generated_at = require_utc(self._clock.now_utc(), "generated_at")
        git = self._git_reader.read_head(config.repo_dir)
        context = CollectionContext(
            repo_dir=config.repo_dir,
            generated_at=generated_at,
            trigger=config.trigger,
            app_version=config.app_version,
            git=git,
            history_store=self._history_store,
            descriptors=self._registry.descriptors(),
        )
        snapshots, collector_errors = self._collect_all(context, config)
        if config.write_history:
            self._history_store.write_meta(generated_at)
        manifest = SiteManifest(
            app_version=config.app_version,
            generated_at=generated_at,
            trigger=config.trigger,
            git=git,
            sections=tuple(snap.to_manifest_entry() for snap in snapshots),
        )
        manifest_path, section_paths = _write_bundle(config.out_dir, manifest, snapshots)
        return BuildResult(manifest, snapshots, manifest_path, section_paths, collector_errors)

    def _collect_all(
        self, context: CollectionContext, config: BuildConfig
    ) -> tuple[tuple[SectionSnapshot, ...], dict[str, str]]:
        snapshots: list[SectionSnapshot] = []
        errors: dict[str, str] = {}
        for collector in self._registry.collectors():
            snapshot, error = self._run_collector(collector, context, config)
            snapshots.append(snapshot)
            if error is not None:
                errors[collector.section_id] = error
        return tuple(snapshots), errors

    def _run_collector(
        self, collector: SectionCollector, context: CollectionContext, config: BuildConfig
    ) -> tuple[SectionSnapshot, str | None]:
        try:
            result = collector.collect(context)
        except Exception as exc:
            if config.strict:
                raise BuildError(f"Collector {collector.section_id!r} failed: {exc}") from exc
            return _isolated_error_snapshot(collector, context.generated_at, exc), str(exc)
        snapshot = self._apply_history(collector.section_id, result, config.write_history)
        return snapshot, None

    def _apply_history(
        self, section_id: str, result: CollectionResult, write_history: bool
    ) -> SectionSnapshot:
        snapshot = result.snapshot
        if result.history_point is not None:
            if write_history:
                self._history_store.append_history(section_id, result.history_point)
                history = self._history_store.load_history(section_id)
            else:
                history = _merge_history_point(snapshot.history, result.history_point)
            snapshot = replace(snapshot, history=history)
        if write_history and result.persist_latest:
            self._history_store.save_latest(snapshot)
        return snapshot


def _merge_history_point(
    existing: tuple[HistoryPoint, ...], point: HistoryPoint
) -> tuple[HistoryPoint, ...]:
    if any(item.point_id == point.point_id for item in existing):
        return existing
    return tuple(sorted((*existing, point), key=lambda pt: (pt.timestamp, pt.point_id)))


def _isolated_error_snapshot(
    collector: SectionCollector, generated_at: datetime, exc: Exception
) -> SectionSnapshot:
    return SectionSnapshot(
        section_id=collector.section_id,
        category=collector.category,
        title=collector.title,
        generated_at=generated_at,
        status=SectionStatus.ERROR,
        summary=f"Collector failed: {exc}",
        payload={"error": str(exc), "errorType": type(exc).__name__},
        history=(),
        freshness_max_age_seconds=collector.freshness_max_age_seconds,
    )


def _write_bundle(
    out_dir: Path, manifest: SiteManifest, snapshots: tuple[SectionSnapshot, ...]
) -> tuple[Path, tuple[Path, ...]]:
    section_paths: list[Path] = []
    for snapshot in snapshots:
        path = out_dir / snapshot.data_path
        atomic_write_text(path, canonical_json(snapshot.to_dict()) + "\n")
        section_paths.append(path)
    # Write manifest last so readers polling manifest.json never observe
    # references to section files that have not yet been written.
    manifest_path = out_dir / MANIFEST_REL_PATH
    atomic_write_text(manifest_path, canonical_json(manifest.to_dict()) + "\n")
    return manifest_path, tuple(section_paths)
