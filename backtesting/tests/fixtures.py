from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import json
import math
import pathlib

from forecast_data import INTERVAL_SECONDS, ObjectStore
from forecasting import (
    ArtifactManifest,
    EvaluatedSlot,
    Forecast,
    ForecastContext,
    Forecaster,
    ForecasterCodec,
    ForecasterRegistry,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    InMemorySeriesData,
    PersistenceCodec,
    PersistenceForecaster,
    SeriesRef,
    TrainableForecaster,
    default_registry,
    validate_fit_inputs,
    validate_param_keys,
    validate_predict_inputs,
)

from backtesting.metrics import ScoringMetric

T0 = 1_764_547_200
SERIES = SeriesRef("nz_emi", "network", key="VECTOR")
SERIES_HP = SeriesRef("heatpump", "fleet_total")
SERIES_NZ = SeriesRef("nz_emi", "total", key="NZ")


class QuantileMarginForecaster(Forecaster):

    def __init__(
        self, margin_kw: float, *, abstain_mod: int = 0, series_margins: Mapping[str, float] | None = None
    ) -> None:
        self.margin_kw = float(margin_kw)
        self.abstain_mod = int(abstain_mod)
        self.series_margins: tuple[tuple[str, float], ...] = tuple(
            sorted((str(k), float(v)) for k, v in (series_margins or {}).items())
        )
        self._series_margin_map = dict(self.series_margins)
        self._spec = ForecasterSpec("quantile_margin", "1", HistorySpec(3600))

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        if self.abstain_mod > 0 and ((request.origin_utc // INTERVAL_SECONDS) % self.abstain_mod == 0):
            return None
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        margin = self._series_margin_map.get(context.series.canonical_id, self.margin_kw)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            latest.load_kw + margin, self.spec.name, self.spec.version,
        )


class BatchedQuantileMarginForecaster(QuantileMarginForecaster):

    def __init__(self, margin_kw: float, *, batch_size: int = 4, batch_sizes_log: list[int] | None = None) -> None:
        super().__init__(margin_kw)
        self._batch_size = int(batch_size)
        self._batch_sizes_log = batch_sizes_log

    @property
    def preferred_batch_size(self) -> int:
        return self._batch_size

    def predict_batch(
        self, items: Sequence[tuple[ForecastContext, ForecastRequest]]
    ) -> list[Forecast | None]:
        if self._batch_sizes_log is not None:
            self._batch_sizes_log.append(len(items))
        return [self.predict(ctx, req) for ctx, req in items]


class QuantileMarginBlueprint(TrainableForecaster):

    def __init__(
        self,
        *,
        lookback_seconds: int = 7200,
        scale: float = 0.25,
        abstain_mod: int = 0,
        fit_log: list[tuple[int, int, int, int]] | None = None,
        fit_series_log: list[tuple[str, ...]] | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self._spec = ForecasterSpec("quantile_margin", "1", HistorySpec(3600))
        self._train_history = HistorySpec(lookback_seconds)
        self._scale = float(scale)
        self._abstain_mod = int(abstain_mod)
        self._fit_log = fit_log
        self._fit_series_log = fit_series_log
        self._fail_on_call = fail_on_call

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        all_pts = [p for ctx in contexts for p in ctx.target.points]
        if self._fit_series_log is not None:
            self._fit_series_log.append(tuple(ctx.series.canonical_id for ctx in contexts))
        if self._fit_log is not None:
            min_ts = min((p.timestamp_utc for p in all_pts), default=-1)
            max_ts = max((p.timestamp_utc for p in all_pts), default=-1)
            self._fit_log.append((contexts[0].as_of_utc, min_ts, max_ts, len(all_pts)))
            if self._fail_on_call is not None and len(self._fit_log) == self._fail_on_call:
                raise RuntimeError(f"Simulated crash on fit call #{self._fail_on_call}")
        per_series: dict[str, float] = {}
        for ctx in contexts:
            vals = [p.load_kw for p in ctx.target.points if p.load_kw is not None]
            per_series[ctx.series.canonical_id] = ((max(vals) - min(vals)) if vals else 0.0) * self._scale
        mean_margin = sum(per_series.values()) / len(per_series)
        return QuantileMarginForecaster(mean_margin, abstain_mod=self._abstain_mod, series_margins=per_series)


class QuantileMarginCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return "quantile_margin"

    @property
    def model_version(self) -> str:
        return "1"

    @property
    def format_version(self) -> str:
        return "1"

    def serialize(self, forecaster: Forecaster) -> bytes:
        assert isinstance(forecaster, QuantileMarginForecaster)
        payload = {
            "margin_kw": forecaster.margin_kw,
            "abstain_mod": forecaster.abstain_mod,
            "series_margins": dict(forecaster.series_margins),
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Forecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        return QuantileMarginForecaster(
            float(data["margin_kw"]),
            abstain_mod=int(data["abstain_mod"]),
            series_margins=data.get("series_margins"),
        )


class _BlueprintFactory:

    def __init__(
        self,
        fit_log: list[tuple[int, int, int, int]] | None,
        fit_series_log: list[tuple[str, ...]] | None,
        fail_on_call: int | None,
    ) -> None:
        self._fit_log = fit_log
        self._fit_series_log = fit_series_log
        self._fail_on_call = fail_on_call

    def __call__(self, params: Mapping[str, object]) -> TrainableForecaster:
        return QuantileMarginBlueprint(
            lookback_seconds=int(params.get("lookback_seconds", 7200)),  # type: ignore[call-overload]
            scale=float(params.get("scale", 0.25)),  # type: ignore[arg-type]
            abstain_mod=int(params.get("abstain_mod", 0)),  # type: ignore[call-overload]
            fit_log=self._fit_log,
            fit_series_log=self._fit_series_log,
            fail_on_call=self._fail_on_call,
        )


def _build_persistence(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, frozenset({"max_staleness_seconds"}), "persistence")
    return PersistenceForecaster(**params)  # type: ignore[arg-type]


def build_test_registry(
    fit_log: list[tuple[int, int, int, int]] | None = None,
    *,
    fit_series_log: list[tuple[str, ...]] | None = None,
    fail_on_call: int | None = None,
) -> ForecasterRegistry:
    reg = ForecasterRegistry()
    reg.register(PersistenceForecaster().spec, _build_persistence)
    reg.register_codec(PersistenceCodec())
    reg.register_trainable(
        ForecasterSpec("quantile_margin", "1", HistorySpec(3600)),
        _BlueprintFactory(fit_log, fit_series_log, fail_on_call),
    )
    reg.register_codec(QuantileMarginCodec())
    return reg


def _create_from_registry(source: ForecasterRegistry, name: str, params: Mapping[str, object]) -> Forecaster:
    return source.create(name, params)


def build_fast_direct_registry(
    names: Sequence[str] = ("persistence", "seasonal_quantile"),
) -> ForecasterRegistry:
    source = default_registry()
    reg = ForecasterRegistry()
    for name in names:
        spec = source.get_spec(name)
        reg.register(spec, functools.partial(_create_from_registry, source, name))
        reg.register_codec(source.get_codec(spec.name, spec.version))
    return reg


class RecordingObjectStore(ObjectStore):

    def __init__(self, *, fail_ls: Exception | None = None) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, str, str]] = []
        self.fail_ls = fail_ls

    def rsync(self, src: str | pathlib.Path, dst: str | pathlib.Path, *, delete_unmatched: bool = False) -> None:
        del delete_unmatched
        src_dir = pathlib.Path(src)
        prefix = str(dst).rstrip("/") + "/"
        self.calls.append(("rsync", str(src_dir), str(dst)))
        for path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
            self.objects[f"{prefix}{path.relative_to(src_dir).as_posix()}"] = path.read_bytes()

    def cp(self, src: str | pathlib.Path, dst: str | pathlib.Path) -> None:
        src_s, dst_s = str(src), str(dst)
        self.calls.append(("cp", src_s, dst_s))
        if src_s.startswith("gs://") and not dst_s.startswith("gs://"):
            if src_s not in self.objects:
                raise FileNotFoundError(f"Missing fake GCS object: {src_s}")
            pathlib.Path(dst_s).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(dst_s).write_bytes(self.objects[src_s])
            return
        self.objects[dst_s] = pathlib.Path(src_s).read_bytes()

    def ls(self, remote_prefix: str) -> tuple[str, ...]:
        self.calls.append(("ls", remote_prefix, ""))
        if self.fail_ls is not None:
            raise self.fail_ls
        if remote_prefix in self.objects:
            return (remote_prefix,)
        prefix = remote_prefix.rstrip("/") + "/"
        return tuple(sorted(k for k in self.objects if k.startswith(prefix)))


class MaxPredMetric(ScoringMetric):

    @property
    def name(self) -> str:
        return "max_pred_kw"

    @property
    def lower_is_better(self) -> bool:
        return False

    def score(self, slots: Sequence[EvaluatedSlot]) -> float | None:
        vals = [s.predicted_kw for s in slots if s.actual_kw is not None and s.predicted_kw is not None]
        return max(vals) if vals else None


def make_multi_series_loader(
    start_utc: int,
    steps: int,
    series_specs: Sequence[tuple[SeriesRef, float, float]] = (
        (SERIES_HP, 50.0, 10.0),
        (SERIES_NZ, 5000.0, 400.0),
    ),
) -> InMemoryContextLoader:
    records: list[InMemorySeriesData] = []
    for idx, (ref, base_kw, amp_kw) in enumerate(series_specs):
        pts = tuple(
            HistoryPoint(
                start_utc + i * INTERVAL_SECONDS,
                round(base_kw + amp_kw * math.sin(2.0 * math.pi * ((i + idx * 36) % 288) / 288.0), 4),
                1,
            )
            for i in range(steps)
        )
        tz = "America/Los_Angeles" if ref.source == "heatpump" else "Pacific/Auckland"
        records.append(InMemorySeriesData(ref, tz, points=pts))
    return InMemoryContextLoader(tuple(records))


def make_diurnal_loader(
    start_utc: int, steps: int, *, series: SeriesRef = SERIES, missing_every: int = 0
) -> InMemoryContextLoader:
    pts: list[HistoryPoint] = []
    for i in range(steps):
        ts = start_utc + i * INTERVAL_SECONDS
        if missing_every > 0 and i % missing_every == (missing_every - 1):
            pts.append(HistoryPoint(ts, None, 0))
            continue
        load = 100.0 + 20.0 * math.sin(2.0 * math.pi * (i % 288) / 288.0) + 2.5 * math.cos(i / 7.0)
        pts.append(HistoryPoint(ts, round(load, 4), 1))
    rec = InMemorySeriesData(series, "America/Los_Angeles", points=tuple(pts))
    return InMemoryContextLoader((rec,), default_keys={(series.source, series.level): series.key or "VECTOR"})
