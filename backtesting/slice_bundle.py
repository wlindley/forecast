from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Final

from forecast_common.files import atomic_write_text, sha256_file
from forecast_common.validation import (
    require_non_empty_str,
    require_non_neg_int,
    require_timezone,
    validate_sha256_hex,
)
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp, validate_identifier
from forecasting import (
    ArtifactProvenance,
    ContextLoader,
    CovariatePoint,
    ForecasterRegistry,
    ForecasterStore,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemorySeriesData,
    LocalForecasterStore,
    SeriesRef,
    default_registry,
    require_aligned_span,
    validate_artifact_id,
)

from backtesting.specs import ExperimentSpec, ModelCandidateSpec, ModelKind
from backtesting.staging import StagingConfig

SLICE_SCHEMA_VERSION: Final[int] = 1
MANIFEST_FILENAME: Final[str] = "manifest.json"
SERIES_FILENAME: Final[str] = "series.json.gz"
ARTIFACTS_DIRNAME: Final[str] = "artifacts"

_MANIFEST_KEYS = frozenset(
    {"schema_version", "slice_sha256", "series_ids", "export_start_utc", "export_end_utc", "artifact_ids"}
)
_PAYLOAD_KEYS = frozenset({"schema_version", "export_start_utc", "export_end_utc", "series", "default_keys"})
_SERIES_RECORD_KEYS = frozenset({"series", "timezone", "points", "covariates", "cohort_size"})
_OPTIONAL_SERIES_RECORD_KEYS = frozenset({"normalize_by_active_entities"})

__all__ = [
    "ARTIFACTS_DIRNAME",
    "MANIFEST_FILENAME",
    "SERIES_FILENAME",
    "SLICE_SCHEMA_VERSION",
    "ExportWindowPlan",
    "SliceBundleManifest",
    "bundle_artifacts_dir",
    "compute_required_export_window",
    "export_slice_bundle",
    "load_slice_bundle",
]


def _require_non_entity_series(ref: SeriesRef) -> SeriesRef:
    if not isinstance(ref, SeriesRef):
        raise TypeError(f"series must be SeriesRef, got {type(ref).__name__}")
    if ref.level == "entity":
        raise ValueError(f"Public slice bundles forbid entity-level series: {ref.canonical_id!r}")
    return ref


def _validate_keys(
    data: object, expected: frozenset[str], context: str, *, optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = sorted(str(k) for k in keys - (expected | optional))
    missing = sorted(expected - keys)
    if unknown or missing:
        raise ValueError(f"Invalid keys in {context}: unknown={unknown}, missing={missing}")
    return data


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def bundle_artifacts_dir(bundle_dir: Path | str) -> Path:
    return Path(bundle_dir) / ARTIFACTS_DIRNAME


@dataclass(frozen=True)
class ExportWindowPlan:

    export_start_utc: int
    export_end_utc: int
    max_lookback_seconds: int
    covariates: tuple[str, ...]
    series: tuple[SeriesRef, ...]
    artifact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_5m_timestamp(self.export_start_utc)
        validate_5m_timestamp(self.export_end_utc)
        if self.export_start_utc > self.export_end_utc:
            raise ValueError(
                f"export_start_utc ({self.export_start_utc}) must be <= export_end_utc ({self.export_end_utc})"
            )
        require_aligned_span(self.max_lookback_seconds, "max_lookback_seconds", allow_zero=True)
        for cov in self.covariates:
            validate_identifier(cov, "covariate")
        if not self.series:
            raise ValueError("series must be non-empty")
        for ref in self.series:
            _require_non_entity_series(ref)
        for aid in self.artifact_ids:
            validate_artifact_id(aid)


@dataclass(frozen=True)
class SliceBundleManifest:

    schema_version: int
    slice_sha256: str
    series_ids: tuple[str, ...]
    export_start_utc: int
    export_end_utc: int
    artifact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != SLICE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported slice bundle schema_version: {self.schema_version!r}")
        validate_sha256_hex(self.slice_sha256, "slice_sha256")
        if not self.series_ids or len(set(self.series_ids)) != len(self.series_ids):
            raise ValueError("series_ids must be a non-empty tuple of unique non-empty strings")
        for sid in self.series_ids:
            require_non_empty_str(sid, "series_id", trimmed=True)
        validate_5m_timestamp(self.export_start_utc)
        validate_5m_timestamp(self.export_end_utc)
        if self.export_start_utc > self.export_end_utc:
            raise ValueError("export_start_utc must be <= export_end_utc")
        for aid in self.artifact_ids:
            validate_artifact_id(aid)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "slice_sha256": self.slice_sha256,
            "series_ids": list(self.series_ids),
            "export_start_utc": self.export_start_utc,
            "export_end_utc": self.export_end_utc,
            "artifact_ids": list(self.artifact_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SliceBundleManifest:
        m = _validate_keys(data, _MANIFEST_KEYS, "SliceBundleManifest")
        raw_sids = m["series_ids"]
        raw_aids = m["artifact_ids"]
        if not isinstance(raw_sids, list) or not isinstance(raw_aids, list):
            raise ValueError("series_ids and artifact_ids must be JSON lists")
        return cls(
            schema_version=m["schema_version"],
            slice_sha256=m["slice_sha256"],
            series_ids=tuple(raw_sids),
            export_start_utc=m["export_start_utc"],
            export_end_utc=m["export_end_utc"],
            artifact_ids=tuple(raw_aids),
        )


def _candidate_histories(
    candidate: ModelCandidateSpec,
    reg: ForecasterRegistry,
    forecaster_store: ForecasterStore | None,
) -> tuple[tuple[HistorySpec, ...], str | None]:
    if candidate.kind is ModelKind.DIRECT:
        fc = reg.create(candidate.name, candidate.params_dict)
        return (fc.spec.history,), None
    if candidate.kind is ModelKind.TRAINABLE:
        tr = reg.create_trainable(candidate.name, candidate.params_dict)
        return (tr.spec.history, tr.train_history), None
    if forecaster_store is None or candidate.artifact_id is None:
        raise ValueError(f"forecaster_store is required to bundle ARTIFACT candidate {candidate.alias!r}")
    manifest = forecaster_store.get_manifest(candidate.artifact_id)
    if manifest.model_name != candidate.name:
        raise ValueError(
            f"ARTIFACT {candidate.artifact_id!r} model_name={manifest.model_name!r} != {candidate.name!r}"
        )
    return (manifest.history,), candidate.artifact_id


def _collect_spec_requirements(
    spec: ExperimentSpec,
    reg: ForecasterRegistry,
    forecaster_store: ForecasterStore | None,
) -> tuple[int, set[str], list[str]]:
    max_lb = 0
    covs: set[str] = set()
    artifacts: list[str] = []
    histories: list[HistorySpec] = []
    for cand in spec.models:
        c_hists, aid = _candidate_histories(cand, reg, forecaster_store)
        histories.extend(c_hists)
        if aid is not None:
            artifacts.append(aid)
    if spec.include_persistence_baseline and "persistence" in reg.names:
        histories.append(reg.get_spec("persistence").history)
    for h in histories:
        if h.include_children:
            raise ValueError("Public slice bundles forbid include_children=True")
        max_lb = max(max_lb, h.lookback_seconds)
        covs.update(h.covariates)
    return max_lb, covs, artifacts


def _spec_window_bounds(spec: ExperimentSpec, max_lookback_seconds: int) -> tuple[int, int]:
    start = max(0, spec.subset.start_utc - max_lookback_seconds)
    end = spec.subset.end_utc - INTERVAL_SECONDS
    if spec.monte_carlo is not None:
        start = min(start, spec.monte_carlo.calibration_start_utc)
        end = max(end, spec.monte_carlo.calibration_end_utc - INTERVAL_SECONDS)
    return start, end


def _collect_unique_series(specs: Sequence[ExperimentSpec]) -> tuple[SeriesRef, ...]:
    series_list: list[SeriesRef] = []
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, ExperimentSpec):
            raise TypeError(f"specs entries must be ExperimentSpec, got {type(spec).__name__}")
        for ref in spec.series:
            _require_non_entity_series(ref)
            if ref.canonical_id not in seen:
                seen.add(ref.canonical_id)
                series_list.append(ref)
    return tuple(series_list)


def compute_required_export_window(
    specs: Sequence[ExperimentSpec],
    *,
    forecaster_registry: ForecasterRegistry | None = None,
    forecaster_store: ForecasterStore | None = None,
) -> ExportWindowPlan:
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence) or not specs:
        raise ValueError("specs must be a non-empty sequence of ExperimentSpec")
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    series = _collect_unique_series(specs)
    max_lb, covs, artifacts = 0, set[str](), list[str]()
    starts, ends = list[int](), list[int]()
    for spec in specs:
        spec_lb, spec_covs, spec_arts = _collect_spec_requirements(spec, reg, forecaster_store)
        max_lb = max(max_lb, spec_lb)
        covs.update(spec_covs)
        artifacts.extend(spec_arts)
        s_start, s_end = _spec_window_bounds(spec, spec_lb)
        starts.append(s_start)
        ends.append(s_end)
    return ExportWindowPlan(
        export_start_utc=min(starts),
        export_end_utc=max(ends),
        max_lookback_seconds=max_lb,
        covariates=tuple(sorted(covs)),
        series=series,
        artifact_ids=tuple(dict.fromkeys(artifacts)),
    )


def _merge_chunk_context(
    ctx_points: Sequence[HistoryPoint],
    ctx_covariates: Sequence[tuple[str, Sequence[CovariatePoint]]],
    plan: ExportWindowPlan,
    points_by_ts: dict[int, HistoryPoint],
    cov_by_name: dict[str, dict[int, CovariatePoint]],
) -> None:
    for pt in ctx_points:
        if plan.export_start_utc <= pt.timestamp_utc <= plan.export_end_utc:
            points_by_ts[pt.timestamp_utc] = pt
    for cname, cpts in ctx_covariates:
        bucket = cov_by_name.setdefault(cname, {})
        for cpt in cpts:
            if plan.export_start_utc <= cpt.timestamp_utc <= plan.export_end_utc:
                bucket[cpt.timestamp_utc] = cpt


def _load_chunked_series_records(
    loader: ContextLoader,
    resolved_list: Sequence[SeriesRef],
    plan: ExportWindowPlan,
    staging_config: StagingConfig,
) -> list[InMemorySeriesData]:
    points_by_ref: dict[SeriesRef, dict[int, HistoryPoint]] = {r: {} for r in resolved_list}
    cov_by_ref: dict[SeriesRef, dict[str, dict[int, CovariatePoint]]] = {
        r: {c: {} for c in plan.covariates} for r in resolved_list
    }
    meta_by_ref: dict[SeriesRef, tuple[str, int | None, bool | None]] = {}
    cur = plan.export_start_utc
    while cur <= plan.export_end_utc:
        chunk_end = min(cur + staging_config.chunk_seconds - INTERVAL_SECONDS, plan.export_end_utc)
        lb = chunk_end - cur + INTERVAL_SECONDS
        batch = loader.load_contexts_batch(resolved_list, as_of_utc=chunk_end, history_spec=HistorySpec(lb, plan.covariates))
        for ref in resolved_list:
            ctx = batch[ref]
            meta_by_ref[ref] = (ctx.timezone, ctx.cohort_size, ctx.normalize_by_active_entities)
            _merge_chunk_context(ctx.target.points, ctx.target.covariates, plan, points_by_ref[ref], cov_by_ref[ref])
        cur = chunk_end + INTERVAL_SECONDS
    out: list[InMemorySeriesData] = []
    for ref in resolved_list:
        tz_name, cohort_size, normalize_flag = meta_by_ref[ref]
        pts = tuple(points_by_ref[ref][ts] for ts in sorted(points_by_ref[ref]))
        covs = tuple((c, tuple(cov_by_ref[ref][c][ts] for ts in sorted(cov_by_ref[ref][c]))) for c in sorted(cov_by_ref[ref]))
        out.append(InMemorySeriesData(ref, tz_name, points=pts, covariates=covs, cohort_size=cohort_size, normalize_by_active_entities=normalize_flag))
    return out


def _serialize_series_record(rec: InMemorySeriesData) -> dict[str, Any]:
    out: dict[str, Any] = {
        "series": rec.series.to_dict(),
        "timezone": rec.timezone,
        "cohort_size": rec.cohort_size,
        "points": [[p.timestamp_utc, p.load_kw, p.active_entities] for p in rec.points],
        "covariates": [[name, [[cp.timestamp_utc, cp.value] for cp in pts]] for name, pts in rec.covariates],
    }
    if rec.normalize_by_active_entities is not None:
        out["normalize_by_active_entities"] = rec.normalize_by_active_entities
    return out


def _copy_bundled_artifacts(
    artifact_ids: tuple[str, ...],
    out_dir: Path,
    reg: ForecasterRegistry,
    forecaster_store: ForecasterStore | None,
) -> None:
    if not artifact_ids:
        return
    if forecaster_store is None:
        raise ValueError("forecaster_store is required to copy bundled artifacts")
    dest_root = bundle_artifacts_dir(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_store = LocalForecasterStore(dest_root, reg)
    for aid in artifact_ids:
        loaded = forecaster_store.load(aid)
        if isinstance(forecaster_store, LocalForecasterStore):
            src_dir, dst_dir = forecaster_store.artifact_dir(aid), dest_store.artifact_dir(aid)
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_dir / "manifest.json", dst_dir / "manifest.json")
            shutil.copy2(src_dir / "payload.bin", dst_dir / "payload.bin")
        else:
            m = loaded.manifest
            prov = ArtifactProvenance(
                m.artifact_id, m.series, m.trained_as_of_utc, m.horizon_seconds, m.target_quantile, m.created_utc, m.tags
            )
            dest_store.save(loaded.forecaster, prov, overwrite=True)


def _export_records_and_defaults(
    source_loader: ContextLoader, plan: ExportWindowPlan, staging_config: StagingConfig,
) -> tuple[list[InMemorySeriesData], list[list[str]]]:
    resolved_list: list[SeriesRef] = []
    seen_resolved: set[str] = set()
    default_keys: list[list[str]] = []
    for ref in plan.series:
        resolved = _require_non_entity_series(source_loader.resolve_series(ref))
        if ref.key is None and resolved.key is not None:
            default_keys.append([ref.source, ref.level, resolved.key])
        if resolved.canonical_id not in seen_resolved:
            seen_resolved.add(resolved.canonical_id)
            resolved_list.append(resolved)
    records = _load_chunked_series_records(source_loader, resolved_list, plan, staging_config)
    return records, default_keys


def _write_slice_payload(
    out_path: Path, plan: ExportWindowPlan, records: list[InMemorySeriesData], default_keys: list[list[str]],
) -> SliceBundleManifest:
    payload = {
        "schema_version": SLICE_SCHEMA_VERSION, "export_start_utc": plan.export_start_utc,
        "export_end_utc": plan.export_end_utc, "series": [_serialize_series_record(r) for r in records],
        "default_keys": default_keys,
    }
    compressed = gzip.compress(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0
    )
    out_path.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(out_path / SERIES_FILENAME, compressed)
    manifest = SliceBundleManifest(
        schema_version=SLICE_SCHEMA_VERSION, slice_sha256=hashlib.sha256(compressed).hexdigest(),
        series_ids=tuple(r.series.canonical_id for r in records),
        export_start_utc=plan.export_start_utc, export_end_utc=plan.export_end_utc, artifact_ids=plan.artifact_ids,
    )
    atomic_write_text(out_path / MANIFEST_FILENAME, json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    return manifest


def export_slice_bundle(
    source_loader: ContextLoader,
    specs: Sequence[ExperimentSpec],
    out_dir: Path | str,
    *,
    forecaster_registry: ForecasterRegistry | None = None,
    forecaster_store: ForecasterStore | None = None,
    staging_config: StagingConfig = StagingConfig(),
) -> SliceBundleManifest:
    if not isinstance(source_loader, ContextLoader):
        raise TypeError(f"source_loader must implement ContextLoader, got {type(source_loader).__name__}")
    if not isinstance(staging_config, StagingConfig):
        raise TypeError(f"staging_config must be StagingConfig, got {type(staging_config).__name__}")
    reg = forecaster_registry if forecaster_registry is not None else default_registry()
    plan = compute_required_export_window(specs, forecaster_registry=reg, forecaster_store=forecaster_store)
    records, default_keys = _export_records_and_defaults(source_loader, plan, staging_config)
    out_path = Path(out_dir)
    _copy_bundled_artifacts(plan.artifact_ids, out_path, reg, forecaster_store)
    return _write_slice_payload(out_path, plan, records, default_keys)


def _parse_series_record(raw: object, start_utc: int, end_utc: int) -> InMemorySeriesData:
    m = _validate_keys(raw, _SERIES_RECORD_KEYS, "slice series record", optional=_OPTIONAL_SERIES_RECORD_KEYS)
    series = _require_non_entity_series(SeriesRef.from_dict(m["series"]))
    tz_name = require_timezone(m["timezone"])
    cohort_size = m["cohort_size"]
    if cohort_size is not None:
        require_non_neg_int(cohort_size, "cohort_size")
    norm = m.get("normalize_by_active_entities")
    if norm is not None and not isinstance(norm, bool):
        raise ValueError(f"normalize_by_active_entities must be bool or None, got {norm!r}")
    points = _parse_history_points(m["points"], start_utc, end_utc)
    covariates = _parse_covariates(m["covariates"], start_utc, end_utc)
    return InMemorySeriesData(
        series, tz_name, points=points, covariates=covariates,
        cohort_size=cohort_size, normalize_by_active_entities=norm,
    )


def _parse_history_points(raw: object, start_utc: int, end_utc: int) -> tuple[HistoryPoint, ...]:
    if not isinstance(raw, list):
        raise ValueError("points must be a JSON list")
    out: list[HistoryPoint] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError(f"Invalid point entry: {item!r}")
        pt = HistoryPoint(item[0], item[1], item[2])
        if pt.timestamp_utc < start_utc or pt.timestamp_utc > end_utc:
            raise ValueError(f"Point timestamp {pt.timestamp_utc} outside [{start_utc}, {end_utc}]")
        out.append(pt)
    return tuple(out)


def _parse_covariates(
    raw: object, start_utc: int, end_utc: int,
) -> tuple[tuple[str, tuple[CovariatePoint, ...]], ...]:
    if not isinstance(raw, list):
        raise ValueError("covariates must be a JSON list")
    out: list[tuple[str, tuple[CovariatePoint, ...]]] = []
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], list):
            raise ValueError(f"Invalid covariate entry: {entry!r}")
        name = validate_identifier(entry[0], "covariate")
        pts: list[CovariatePoint] = []
        for item in entry[1]:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"Invalid covariate point: {item!r}")
            cpt = CovariatePoint(item[0], item[1])
            if cpt.timestamp_utc < start_utc or cpt.timestamp_utc > end_utc:
                raise ValueError(f"Covariate timestamp {cpt.timestamp_utc} outside [{start_utc}, {end_utc}]")
            pts.append(cpt)
        out.append((name, tuple(pts)))
    return tuple(out)


def _parse_default_keys(raw: object) -> dict[tuple[str, str], str]:
    if not isinstance(raw, list):
        raise ValueError("default_keys must be a JSON list")
    out: dict[tuple[str, str], str] = {}
    for item in raw:
        if not isinstance(item, list) or len(item) != 3 or not all(isinstance(x, str) and x for x in item):
            raise ValueError(f"Invalid default_keys entry: {item!r}")
        out[(item[0], item[1])] = item[2]
    return out


def load_slice_bundle(bundle_dir: Path | str) -> tuple[InMemoryContextLoader, SliceBundleManifest]:
    root = Path(bundle_dir)
    manifest_path = root / MANIFEST_FILENAME
    series_path = root / SERIES_FILENAME
    if not manifest_path.is_file() or not series_path.is_file():
        raise FileNotFoundError(f"Incomplete slice bundle in {root}")
    manifest = SliceBundleManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    actual_sha = sha256_file(series_path)
    if actual_sha != manifest.slice_sha256:
        raise ValueError(f"Slice bundle SHA-256 mismatch: expected {manifest.slice_sha256}, got {actual_sha}")
    raw_payload = json.loads(gzip.decompress(series_path.read_bytes()).decode("utf-8"))
    payload = _validate_keys(raw_payload, _PAYLOAD_KEYS, "slice payload")
    if payload["schema_version"] != manifest.schema_version:
        raise ValueError("Slice payload schema_version does not match manifest")
    if payload["export_start_utc"] != manifest.export_start_utc or payload["export_end_utc"] != manifest.export_end_utc:
        raise ValueError("Slice payload window does not match manifest")
    raw_series = payload["series"]
    if not isinstance(raw_series, list) or not raw_series:
        raise ValueError("Slice payload series must be a non-empty list")
    records = tuple(
        _parse_series_record(item, manifest.export_start_utc, manifest.export_end_utc) for item in raw_series
    )
    if tuple(r.series.canonical_id for r in records) != manifest.series_ids:
        raise ValueError("Slice payload series_ids do not match manifest")
    return InMemoryContextLoader(records, default_keys=_parse_default_keys(payload["default_keys"])), manifest
