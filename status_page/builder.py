from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from forecast_common.clock import Clock, require_utc
from forecast_common.files import atomic_write_text
from forecast_common.validation import require_non_empty_str
from status_page.boundaries.git import GitReader
from status_page.codecs import canonical_json
from status_page.collectors.base import (
    CollectionContext,
    CollectionResult,
    SectionCollector,
    build_error_snapshot,
)
from status_page.history_store import HistoryStore, merge_history_points
from status_page.models import SectionSnapshot, SiteManifest
from status_page.registry import CollectorRegistry
from status_page.validator import MANIFEST_REL_PATH

__all__ = ("BuildConfig", "BuildError", "BuildResult", "SiteBuilder")


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class BuildConfig:

    repo_dir: Path
    out_dir: Path
    trigger: str = "manual"
    app_version: str = "dev"
    strict: bool = False
    write_history: bool = True
    reuse_in_ci: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "repo_dir", Path(self.repo_dir))
        object.__setattr__(self, "out_dir", Path(self.out_dir))
        require_non_empty_str(self.trigger, "trigger")
        require_non_empty_str(self.app_version, "app_version")


@dataclass(frozen=True)
class BuildResult:

    manifest: SiteManifest
    snapshots: tuple[SectionSnapshot, ...]
    manifest_path: Path
    section_paths: tuple[Path, ...]
    collector_errors: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "collector_errors", MappingProxyType(dict(self.collector_errors)))


class SiteBuilder:

    def __init__(
        self, registry: CollectorRegistry, history_store: HistoryStore,
        clock: Clock, git_reader: GitReader,
        *,
        write_history_store: HistoryStore | None = None,
    ) -> None:
        self._registry = registry
        self._history_store = history_store
        self._write_history_store = write_history_store if write_history_store is not None else history_store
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
            self._write_history_store.write_meta(generated_at)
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

    def _try_reuse_cached(self, section_id: str) -> SectionSnapshot | None:
        latest = self._history_store.load_latest(section_id)
        if latest is None:
            return None
        history = self._history_store.load_history(section_id)
        return replace(latest, history=history if history else latest.history)

    def _run_collector(
        self, collector: SectionCollector, context: CollectionContext, config: BuildConfig
    ) -> tuple[SectionSnapshot, str | None]:
        if config.reuse_in_ci and collector.descriptor.mode == "in_ci":
            cached = self._try_reuse_cached(collector.section_id)
            if cached is not None:
                return cached, None
        try:
            result = collector.collect(context)
        except Exception as exc:
            if config.strict:
                raise BuildError(f"Collector {collector.section_id!r} failed: {exc}") from exc
            return build_error_snapshot(collector.descriptor, context.generated_at, "Collector failed", exc), str(exc)
        snapshot = self._apply_history(collector.section_id, result, config.write_history)
        return snapshot, None

    def _apply_history(
        self, section_id: str, result: CollectionResult, write_history: bool
    ) -> SectionSnapshot:
        snapshot = result.snapshot
        if result.history_point is not None:
            if write_history:
                self._write_history_store.append_history(section_id, result.history_point)
                if self._write_history_store is self._history_store:
                    history = self._history_store.load_history(section_id)
                else:
                    history = merge_history_points(
                        self._history_store.load_history(section_id),
                        self._write_history_store.load_history(section_id),
                        prefer_incoming=True,
                    )
            else:
                history = merge_history_points(snapshot.history, (result.history_point,))
            snapshot = replace(snapshot, history=history)
        if write_history and result.persist_latest:
            self._write_history_store.save_latest(snapshot)
        return snapshot


def _write_bundle(
    out_dir: Path, manifest: SiteManifest, snapshots: tuple[SectionSnapshot, ...]
) -> tuple[Path, tuple[Path, ...]]:
    section_paths: list[Path] = []
    for snapshot in snapshots:
        path = out_dir / snapshot.data_path
        atomic_write_text(path, canonical_json(snapshot.to_dict()) + "\n")
        section_paths.append(path)
    manifest_path = out_dir / MANIFEST_REL_PATH
    atomic_write_text(manifest_path, canonical_json(manifest.to_dict()) + "\n")
    return manifest_path, tuple(section_paths)
