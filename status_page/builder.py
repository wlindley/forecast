from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
from types import MappingProxyType

from typing import Any

from forecast_common import extract_trace_paths, trace_filename_from_path
from forecast_common.clock import Clock, format_iso_utc, require_utc
from forecast_common.files import atomic_write_text
from forecast_common.validation import require_non_empty_str
from status_page.boundaries.git import GitReader
from status_page.codecs import canonical_json, thaw_json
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

_HORIZON_SPECS: tuple[tuple[str, int, str], ...] = (
    ("1h", 3600, "1 Hour Ahead"),
    ("1w", 7 * 86400, "1 Week Ahead"),
    ("1m", 30 * 86400, "1 Month Ahead (30d)"),
)
_HORIZON_PARENT_SECTIONS: frozenset[str] = frozenset({"active_model", "models"})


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


def _geomean_wql(values: Sequence[float]) -> float:
    if any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _best_balanced_model_alias(rows: Sequence[Any]) -> str | None:
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        alias, sid, raw_wql = row.get("modelAlias"), row.get("seriesId"), row.get("normalizedPinballPct")
        if not isinstance(alias, str) or not alias or not isinstance(sid, str) or not sid:
            continue
        if not isinstance(raw_wql, (int, float)) or isinstance(raw_wql, bool) or not math.isfinite(raw_wql) or raw_wql < 0:
            continue
        grouped.setdefault(alias, {}).setdefault(sid, []).append(float(raw_wql))
    scored = [
        (alias, len(by_series), _geomean_wql([sum(vs) / len(vs) for vs in by_series.values()]))
        for alias, by_series in grouped.items() if by_series
    ]
    if not scored:
        return None
    max_series = max(item[1] for item in scored)
    best = min((item for item in scored if item[1] == max_series), key=lambda item: (item[2], item[0]))
    return best[0]


def _downsample_headroom_spark(raw_headroom: Any, *, max_points: int = 30) -> list[float]:
    if not isinstance(raw_headroom, (list, tuple)) or max_points <= 0:
        return []
    vals: list[float] = []
    for item in raw_headroom:
        if not isinstance(item, Mapping):
            continue
        raw = item.get("maxMarginPct")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            vals.append(round(float(raw), 3))
    n = len(vals)
    if n <= max_points:
        return vals
    return [
        max(vals[(i * n) // max_points : ((i + 1) * n) // max_points])
        for i in range(max_points)
    ]


def _active_model_companion_extras(payload: Mapping[str, Any]) -> dict[str, Any]:
    af = payload.get("activeForecaster")
    blended = payload.get("blendedWindows")
    w30 = blended.get("30d") if isinstance(blended, Mapping) else None
    return {
        "activeForecasterId": af.get("forecasterId") if isinstance(af, Mapping) else None,
        "coverage30dPct": w30.get("coveragePct") if isinstance(w30, Mapping) else None,
        "normalizedPinball30dPct": w30.get("normalizedPinballPct") if isinstance(w30, Mapping) else None,
        "exceedances30d": w30.get("exceedanceCount") if isinstance(w30, Mapping) else None,
        "evaluatedSlots30d": w30.get("evaluatedSlots") if isinstance(w30, Mapping) else None,
        "scoredSlots30d": w30.get("scoredSlots") if isinstance(w30, Mapping) else None,
        "headroomSpark30d": _downsample_headroom_spark(payload.get("headroom30d"), max_points=30),
    }


def _companion_summary_extras(parent_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if parent_id == "active_model":
        return _active_model_companion_extras(payload)
    lb = payload.get("leaderboard")
    rows = lb if isinstance(lb, (list, tuple)) else ()
    aliases = {str(r.get("modelAlias")) for r in rows if isinstance(r, Mapping) and r.get("modelAlias")}
    skipped = payload.get("skippedModels")
    recent = payload.get("recentRuns")
    first_run = recent[0] if isinstance(recent, (list, tuple)) and recent and isinstance(recent[0], Mapping) else None
    best_alias = _best_balanced_model_alias(rows)
    if best_alias is None and first_run is not None:
        best_alias = first_run.get("bestModelAlias")
    return {
        "modelCount": len(aliases),
        "skippedCount": len(skipped) if isinstance(skipped, (list, tuple)) else 0,
        "bestModelAlias": best_alias,
    }


def _build_companion_index_entry(
    parent_id: str, slug: str, horizon_seconds: int, label: str, snap: SectionSnapshot,
) -> dict[str, Any]:
    return {
        "slug": slug, "horizonSeconds": horizon_seconds, "label": label,
        "sectionId": snap.section_id, "dataPath": snap.data_path,
        "status": snap.status.value, "generatedAt": format_iso_utc(snap.generated_at),
        "summary": snap.summary, **_companion_summary_extras(parent_id, snap.payload),
    }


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
            repo_dir=config.repo_dir, generated_at=generated_at, trigger=config.trigger,
            app_version=config.app_version, git=git, history_store=self._history_store,
            descriptors=self._registry.descriptors(),
        )
        raw_snapshots, collector_errors = self._collect_all(context, config)
        snapshots, companions = self._attach_horizon_companions(raw_snapshots)
        if config.write_history:
            self._write_history_store.write_meta(generated_at)
        manifest = SiteManifest(
            app_version=config.app_version, generated_at=generated_at, trigger=config.trigger,
            git=git, sections=tuple(snap.to_manifest_entry() for snap in snapshots),
        )
        manifest_path, section_paths = _write_bundle(
            config.out_dir, manifest, snapshots, companions, self._history_store
        )
        return BuildResult(manifest, snapshots, manifest_path, section_paths, collector_errors)

    def _attach_horizon_companions(
        self, snapshots: tuple[SectionSnapshot, ...],
    ) -> tuple[tuple[SectionSnapshot, ...], tuple[SectionSnapshot, ...]]:
        enriched: list[SectionSnapshot] = []
        companions: list[SectionSnapshot] = []
        for snap in snapshots:
            if snap.section_id not in _HORIZON_PARENT_SECTIONS:
                enriched.append(snap)
                continue
            entries: list[dict[str, Any]] = []
            for slug, horizon_s, label in _HORIZON_SPECS:
                comp = self._try_reuse_cached(f"{snap.section_id}_{slug}")
                if comp is None:
                    continue
                companions.append(comp)
                entries.append(_build_companion_index_entry(snap.section_id, slug, horizon_s, label, comp))
            if entries:
                payload = dict(thaw_json(snap.payload))
                payload["horizons"] = entries
                enriched.append(replace(snap, payload=payload))
            else:
                enriched.append(snap)
        return tuple(enriched), tuple(companions)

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


def _write_referenced_traces(
    out_dir: Path,
    snapshots: Sequence[SectionSnapshot],
    history_store: HistoryStore | None,
) -> None:
    if history_store is None:
        return
    written: set[str] = set()
    for snap in snapshots:
        for tp in extract_trace_paths(snap.payload):
            if tp in written:
                continue
            raw = history_store.load_trace_raw(trace_filename_from_path(tp))
            if raw is not None:
                atomic_write_text(out_dir / tp, raw if raw.endswith("\n") else raw + "\n")
                written.add(tp)


def _write_bundle(
    out_dir: Path,
    manifest: SiteManifest,
    snapshots: tuple[SectionSnapshot, ...],
    companions: tuple[SectionSnapshot, ...] = (),
    history_store: HistoryStore | None = None,
) -> tuple[Path, tuple[Path, ...]]:
    section_paths: list[Path] = []
    all_snaps = (*snapshots, *companions)
    for snapshot in all_snaps:
        path = out_dir / snapshot.data_path
        atomic_write_text(path, canonical_json(snapshot.to_dict()) + "\n")
        section_paths.append(path)
    _write_referenced_traces(out_dir, all_snaps, history_store)
    manifest_path = out_dir / MANIFEST_REL_PATH
    atomic_write_text(manifest_path, canonical_json(manifest.to_dict()) + "\n")
    return manifest_path, tuple(section_paths)
