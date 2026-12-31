from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    Forecaster,
    ForecasterCodec,
    TrainableForecaster,
    TrainableForecasterRegistration,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines._chronos2_runtime import (
    MAX_CONTEXT_STEPS as C2_MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES as C2_NATIVE_QUANTILES,
    TorchChronos2Backend,
)
from forecasting.baselines._chronos3_runtime import (
    DEFAULT_CHRONOS3_MODEL_ID,
    IDX_Q50 as C3_IDX_Q50,
    IDX_Q99 as C3_IDX_Q99,
    IDX_Q999 as C3_IDX_Q999,
    MAX_CONTEXT_STEPS as C3_MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES as C3_NATIVE_QUANTILES,
    TorchChronos3Backend,
)
from forecasting.baselines._chronos_shared import (
    ChronosBackend,
    ChronosInferenceRequest,
    build_calendar_covariates,
)
from forecasting.models import (
    ArtifactManifest,
    ComputeTier,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    deserialize_series_tails,
    fit_per_series_tails,
    predict_tail_quantile,
    select_series_tail,
    serialize_series_tails,
)
from forecasting.trainable._series import extract_series_grid

CALIBRATED_CHRONOS_MODEL_NAME = "calibrated_chronos"
CALIBRATED_CHRONOS3_MODEL_NAME = "calibrated_chronos3"
CALIBRATED_CHRONOS_MODEL_VERSION = "1"
CALIBRATED_CHRONOS_FORMAT_VERSION = "1"
CHRONOS2_BACKBONE = "chronos2"
CHRONOS3_BACKBONE = "chronos3"
VALID_BACKBONES = frozenset({CHRONOS2_BACKBONE, CHRONOS3_BACKBONE})
DEFAULT_CHRONOS_MODEL_ID = "autogluon/chronos-2-small"
DEFAULT_CHRONOS3_CONTEXT_STEPS = 2016
_SECONDS_PER_DAY = 86_400
_IDX_Q50 = 10
_IDX_Q95 = 19
_IDX_Q99 = 20
_SPREAD_EPS = 1e-4
_OPTIONAL_CONFIG_KEYS = frozenset({"backbone", "symmetric_averaging"})


@dataclass(frozen=True)
class CalibratedChronosConfig:

    model_id: str = DEFAULT_CHRONOS_MODEL_ID
    device: str = "cpu"
    train_lookback_seconds: int = 45 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 30 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    context_steps: int = 512
    calibration_origins: int = 48
    min_valid_points: int = 24
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True
    backbone: str = CHRONOS2_BACKBONE
    symmetric_averaging: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        ctx_steps = require_pos_int(self.context_steps, "context_steps")
        require_pos_int(self.calibration_origins, "calibration_origins")
        require_pos_int(self.min_valid_points, "min_valid_points")
        if self.backbone not in VALID_BACKBONES:
            raise ValueError(f"backbone must be one of {sorted(VALID_BACKBONES)}, got {self.backbone!r}")
        max_ctx = C3_MAX_CONTEXT_STEPS if self.backbone == CHRONOS3_BACKBONE else C2_MAX_CONTEXT_STEPS
        if ctx_steps > max_ctx:
            raise ValueError(f"context_steps ({ctx_steps}) exceeds {self.backbone} context limit ({max_ctx})")
        for flag_name in ("normalize_by_active_entities", "use_calendar_covariates", "symmetric_averaging"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be bool")
        if self.backbone == CHRONOS2_BACKBONE and self.symmetric_averaging:
            raise ValueError("symmetric_averaging is only supported for chronos3 backbone")

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            f.name: getattr(self, f.name) for f in fields(self) if f.name not in _OPTIONAL_CONFIG_KEYS
        }
        if self.backbone != CHRONOS2_BACKBONE:
            data["backbone"] = self.backbone
        if self.symmetric_averaging:
            data["symmetric_averaging"] = self.symmetric_averaging
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CalibratedChronosConfig:
        all_keys = {f.name for f in fields(cls)}
        required = all_keys - _OPTIONAL_CONFIG_KEYS
        keys = set(data)
        if not (required <= keys <= all_keys):
            raise ValueError(f"Invalid CalibratedChronosConfig keys: {sorted(data)}")
        merged: dict[str, object] = {
            "backbone": CHRONOS2_BACKBONE,
            "symmetric_averaging": False,
            **data,
        }
        return cls(**merged)  # type: ignore[arg-type]


def default_chronos3_calibrated_config() -> CalibratedChronosConfig:
    return CalibratedChronosConfig(
        model_id=DEFAULT_CHRONOS3_MODEL_ID,
        context_steps=DEFAULT_CHRONOS3_CONTEXT_STEPS,
        backbone=CHRONOS3_BACKBONE,
    )


def _resolve_calibrated_config(
    base: CalibratedChronosConfig, overrides: Mapping[str, object]
) -> CalibratedChronosConfig:
    if not overrides:
        return base
    valid_keys = {f.name for f in fields(CalibratedChronosConfig)}
    unknown = set(overrides) - valid_keys
    if unknown:
        raise ValueError(f"Unknown CalibratedChronosConfig parameters: {sorted(unknown)!r}")
    merged: dict[str, object] = {f.name: getattr(base, f.name) for f in fields(CalibratedChronosConfig)}
    merged.update(overrides)
    if "backbone" in overrides and "model_id" not in overrides and overrides["backbone"] != base.backbone:
        merged["model_id"] = (
            DEFAULT_CHRONOS3_MODEL_ID if overrides["backbone"] == CHRONOS3_BACKBONE else DEFAULT_CHRONOS_MODEL_ID
        )
    return CalibratedChronosConfig(**merged)  # type: ignore[arg-type]


def _build_backend(config: CalibratedChronosConfig, backend: ChronosBackend | None) -> ChronosBackend:
    if backend is not None:
        if not isinstance(backend, ChronosBackend):
            raise TypeError(f"backend must be ChronosBackend or None, got {type(backend).__name__}")
        return backend
    if config.backbone == CHRONOS3_BACKBONE:
        return TorchChronos3Backend(config.model_id, config.device, symmetric_averaging=config.symmetric_averaging)
    return TorchChronos2Backend(config.model_id, config.device)


def _neutral_cold_start_tail() -> EvtConformalTail:
    return EvtConformalTail(
        threshold_quantile=0.95,
        threshold_u=0.0,
        gpd_beta=0.0,
        gpd_xi=0.0,
        empirical_q50=0.0,
        empirical_q95=0.0,
        empirical_q995=0.0,
        fallback_scale=1e-6,
        n_samples=0,
        n_exceedances=0,
    )


def _step_seconds_for_horizon(horizon_seconds: int) -> int:
    if horizon_seconds <= _SECONDS_PER_DAY:
        return INTERVAL_SECONDS
    if horizon_seconds <= 7 * _SECONDS_PER_DAY:
        return 3600
    return 6 * 3600


def _downsample_grid(
    values: NDArray[np.float64], timestamps_utc: NDArray[np.int64], bucket_steps: int, max_steps: int
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    if bucket_steps <= 1:
        return values[-max_steps:].astype(np.float32), timestamps_utc[-max_steps:]
    n_buckets = min(max_steps, values.size // bucket_steps)
    if n_buckets <= 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    trim = n_buckets * bucket_steps
    reshaped = values[-trim:].reshape(n_buckets, bucket_steps)
    ts_tail = timestamps_utc[-trim:].reshape(n_buckets, bucket_steps)[:, -1]
    counts = np.sum(np.isfinite(reshaped), axis=1)
    means = np.where(counts > 0, np.nansum(reshaped, axis=1) / np.maximum(counts, 1), np.nan)
    return means.astype(np.float32), ts_tail


_AnchorCache = dict[tuple[str, int, int, int, int], tuple[NDArray[np.float64], NDArray[np.float64]]]
_MAX_ANCHOR_CACHE = 64


@dataclass(frozen=True, slots=True)
class _ChronosAnchor:
    q50: float
    q99: float
    q_upper: float
    spread: float


def _align_to_bucket_end(
    values: NDArray[np.float64], timestamps_utc: NDArray[np.int64], step_sec: int
) -> tuple[NDArray[np.float64], NDArray[np.int64], int]:
    if step_sec <= INTERVAL_SECONDS or timestamps_utc.size == 0:
        return values, timestamps_utc, int(timestamps_utc[-1]) if timestamps_utc.size else 0
    aligned_end = (int(timestamps_utc[-1]) // step_sec) * step_sec
    cut = int(np.searchsorted(timestamps_utc, aligned_end, side="right"))
    if cut <= 0:
        return values, timestamps_utc, int(timestamps_utc[-1])
    return values[:cut], timestamps_utc[:cut], int(timestamps_utc[cut - 1])


def _anchor_from_pair(
    row_lo: NDArray[np.float64], row_hi: NDArray[np.float64], frac: float, backbone: str
) -> _ChronosAnchor:
    w = min(1.0, max(0.0, frac))
    row = np.maximum.accumulate((1.0 - w) * row_lo + w * row_hi if w > 0.0 else row_lo)
    if backbone == CHRONOS3_BACKBONE:
        q50, q99, q999 = float(row[C3_IDX_Q50]), float(row[C3_IDX_Q99]), float(row[C3_IDX_Q999])
        return _ChronosAnchor(q50, q99, q999, max(q999 - q50, _SPREAD_EPS))
    q50, q95, q99 = float(row[_IDX_Q50]), float(row[_IDX_Q95]), float(row[_IDX_Q99])
    return _ChronosAnchor(q50, q99, q99, max(q99 - q50, q95 - q50, _SPREAD_EPS))


def _infer_chronos_pair(
    backend: ChronosBackend,
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    step_sec: int,
    pred_len: int,
    tz: ZoneInfo,
    config: CalibratedChronosConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    bucket_steps = max(1, step_sec // INTERVAL_SECONDS)
    target, past_ts = _downsample_grid(values, timestamps_utc, bucket_steps, config.context_steps)
    if int(np.sum(np.isfinite(target))) < config.min_valid_points:
        return None
    req_len = pred_len + (1 if bucket_steps > 1 else 0)
    future_ts = int(past_ts[-1]) + np.arange(1, req_len + 1, dtype=np.int64) * step_sec
    past_cov = build_calendar_covariates(past_ts, tz) if config.use_calendar_covariates else {}
    fut_cov = build_calendar_covariates(future_ts, tz) if config.use_calendar_covariates else {}
    quantiles = C3_NATIVE_QUANTILES if config.backbone == CHRONOS3_BACKBONE else C2_NATIVE_QUANTILES
    q_mat = backend.predict_quantiles(ChronosInferenceRequest(target, past_cov, fut_cov, req_len, quantiles))
    row_lo = np.asarray(q_mat[-2 if bucket_steps > 1 else -1], dtype=np.float64)
    row_hi = np.asarray(q_mat[-1], dtype=np.float64)
    return row_lo, row_hi


def _infer_chronos_anchor(
    backend: ChronosBackend,
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    horizon_seconds: int,
    tz: ZoneInfo,
    config: CalibratedChronosConfig,
    *,
    target_utc: int | None = None,
    cache: _AnchorCache | None = None,
    series_id: str = "",
    scale: float = 1.0,
) -> _ChronosAnchor | None:
    step_sec = _step_seconds_for_horizon(horizon_seconds)
    pred_len = max(1, math.ceil(horizon_seconds / step_sec))
    a_vals, a_ts, aligned_end = _align_to_bucket_end(values, timestamps_utc, step_sec)
    key = (series_id, aligned_end, step_sec, pred_len, int(round(scale * 1e4)))
    pair = cache.get(key) if (cache is not None and step_sec > INTERVAL_SECONDS) else None
    if pair is None:
        pair = _infer_chronos_pair(backend, a_vals, a_ts, step_sec, pred_len, tz, config)
        if pair is None:
            return None
        if cache is not None and step_sec > INTERVAL_SECONDS:
            if len(cache) >= _MAX_ANCHOR_CACHE:
                cache.pop(next(iter(cache)))
            cache[key] = pair
    frac = 0.0 if (target_utc is None or step_sec <= INTERVAL_SECONDS) else (target_utc - (aligned_end + pred_len * step_sec)) / float(step_sec)
    return _anchor_from_pair(pair[0], pair[1], frac, config.backbone)


def _calibrated_description(backbone: str) -> str:
    if backbone == CHRONOS3_BACKBONE:
        return "Multi-scale Chronos-3 adapter with per-series native q999-anchored EVT-conformal calibration."
    return "Multi-scale Chronos-2/3 adapter with per-series q99-anchored EVT-conformal calibration."


class CalibratedChronosForecaster(Forecaster):

    def __init__(
        self,
        config: CalibratedChronosConfig,
        *,
        bias: float,
        tail: EvtConformalTail,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
        backend: ChronosBackend | None = None,
        model_name: str = CALIBRATED_CHRONOS_MODEL_NAME,
    ) -> None:
        self._config = config
        self._bias = require_finite_float(bias, "bias")
        self._tail = tail
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._backend = _build_backend(config, backend)
        self._anchor_cache: _AnchorCache = {}
        self._spec = ForecasterSpec(
            name=require_non_empty_str(model_name, "model_name", trimmed=True),
            version=CALIBRATED_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description=_calibrated_description(config.backbone),
            compute_tier=ComputeTier.HEAVY,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> CalibratedChronosConfig:
        return self._config

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "bias": self._bias,
            "tail": self._tail.to_dict(),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def _calibrated_value(self, series_id: str, anchor: _ChronosAnchor, target_q: float) -> float:
        if target_q <= 0.50:
            return anchor.q50
        if target_q <= 0.99:
            return anchor.q50 + ((target_q - 0.50) / 0.49) * (anchor.q99 - anchor.q50)
        tail = select_series_tail(series_id, self._series_tails, self._tail)
        raw_z = predict_tail_quantile(tail, target_q)
        if self._config.backbone == CHRONOS3_BACKBONE:
            return max(anchor.q99, anchor.q_upper + (self._bias + raw_z) * anchor.spread)
        return anchor.q99 + (self._bias + max(raw_z, 0.0)) * anchor.spread

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        grid = extract_series_grid(
            context, self._config.predict_lookback_seconds, self._config.normalize_by_active_entities
        )
        if grid.latest_ts is None or grid.latest_val is None:
            return None
        staleness = request.origin_utc - grid.latest_ts
        if staleness > self._config.max_staleness_seconds:
            return None
        h_eff = max(INTERVAL_SECONDS, request.target_utc - context.as_of_utc)
        anchor = _infer_chronos_anchor(
            self._backend, grid.values, grid.timestamps_utc, h_eff, ZoneInfo(context.timezone), self._config,
            target_utc=request.target_utc, cache=self._anchor_cache,
            series_id=context.series.canonical_id, scale=grid.scale,
        )
        if anchor is None:
            return None
        raw_pred = self._calibrated_value(context.series.canonical_id, anchor, request.target_quantile)
        meta = (
            ("backbone", self._config.backbone),
            ("cold_start", str(self._is_cold_start).lower()),
            ("staleness_seconds", str(staleness)),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            raw_pred * grid.scale, self._spec.name, self._spec.version, meta,
        )


def _sample_series_scores(
    ctx: ForecastContext, backend: ChronosBackend, h_steps: int, horizon_seconds: int,
    per_series: int, config: CalibratedChronosConfig,
    scores: list[float], ts_list: list[int], sids: list[str],
) -> None:
    grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
    if grid.values.size <= h_steps + config.min_valid_points:
        return
    tz = ZoneInfo(ctx.timezone)
    lo, hi = config.min_valid_points, grid.values.size - h_steps - 1
    sid = ctx.series.canonical_id
    for idx in np.unique(np.linspace(lo, hi, num=min(per_series, hi - lo + 1), dtype=np.intp)):
        fut = float(grid.values[idx + h_steps])
        if not math.isfinite(fut):
            continue
        anchor = _infer_chronos_anchor(
            backend, grid.values[: idx + 1], grid.timestamps_utc[: idx + 1], horizon_seconds, tz, config,
            target_utc=int(grid.timestamps_utc[idx]) + horizon_seconds,
        )
        if anchor is not None:
            scores.append((fut - anchor.q_upper) / anchor.spread)
            ts_list.append(int(grid.timestamps_utc[idx]))
            sids.append(sid)


def _sample_calibration_scores(
    contexts: Sequence[ForecastContext], backend: ChronosBackend, horizon_seconds: int, config: CalibratedChronosConfig,
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[str]]:
    h_steps = max(1, horizon_seconds // INTERVAL_SECONDS)
    scores: list[float] = []
    ts_list: list[int] = []
    sids: list[str] = []
    per_series = max(4, config.calibration_origins // max(len(contexts), 1))
    for ctx in contexts:
        _sample_series_scores(ctx, backend, h_steps, horizon_seconds, per_series, config, scores, ts_list, sids)
    return np.asarray(scores, dtype=np.float64), np.asarray(ts_list, dtype=np.int64), sids


class CalibratedChronosTrainable(TrainableForecaster):

    def __init__(
        self,
        config: CalibratedChronosConfig | None = None,
        *,
        backend: ChronosBackend | None = None,
        model_name: str = CALIBRATED_CHRONOS_MODEL_NAME,
        **overrides: object,
    ) -> None:
        base = CalibratedChronosConfig() if config is None else config
        self._config = _resolve_calibrated_config(base, overrides)
        self._backend = _build_backend(self._config, backend)
        self._spec = ForecasterSpec(
            name=require_non_empty_str(model_name, "model_name", trimmed=True),
            version=CALIBRATED_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description=_calibrated_description(self._config.backbone),
            compute_tier=ComputeTier.HEAVY,
        )
        self._train_history = HistorySpec(lookback_seconds=self._config.train_lookback_seconds)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> CalibratedChronosConfig:
        return self._config

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(
            training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile
        )
        scores, ts_arr, sids = _sample_calibration_scores(contexts, self._backend, horizon_seconds, self._config)
        if scores.size < 4:
            cold_tail = (
                _neutral_cold_start_tail()
                if self._config.backbone == CHRONOS3_BACKBONE
                else cold_start_tail(0.25)
            )
            return CalibratedChronosForecaster(
                self._config, bias=0.0, tail=cold_tail,
                is_cold_start=True, backend=self._backend, model_name=self._spec.name,
            )
        global_tail, series_tails = fit_per_series_tails(
            scores, ts_arr, sids, cluster_gap_seconds=horizon_seconds, min_series_samples=8
        )
        return CalibratedChronosForecaster(
            self._config, bias=0.0, tail=global_tail, series_tails=series_tails,
            is_cold_start=False, backend=self._backend, model_name=self._spec.name,
        )


class CalibratedChronosCodec(ForecasterCodec):

    def __init__(self, model_name: str = CALIBRATED_CHRONOS_MODEL_NAME) -> None:
        self._model_name = require_non_empty_str(model_name, "model_name", trimmed=True)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return CALIBRATED_CHRONOS_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return CALIBRATED_CHRONOS_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, CalibratedChronosForecaster):
            raise TypeError(f"Expected CalibratedChronosForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.name != self._model_name:
            raise ValueError(f"Expected model_name {self._model_name!r}, got {forecaster.spec.name!r}")
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> CalibratedChronosForecaster:
        if manifest.format_version != CALIBRATED_CHRONOS_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported CalibratedChronosCodec format_version {manifest.format_version!r}, "
                f"expected {CALIBRATED_CHRONOS_FORMAT_VERSION!r}"
            )
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid CalibratedChronosForecaster payload")
        return CalibratedChronosForecaster(
            config=CalibratedChronosConfig.from_dict(data["config"]),
            bias=require_finite_float(data["bias"], "bias"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            series_tails=deserialize_series_tails(data.get("series_tails")),
            is_cold_start=bool(data.get("is_cold_start", False)),
            model_name=self._model_name,
        )


def _build_calibrated_chronos(params: Mapping[str, object]) -> TrainableForecaster:
    return CalibratedChronosTrainable(None, backend=None, **params) if params else CalibratedChronosTrainable()


def _build_calibrated_chronos3(params: Mapping[str, object]) -> TrainableForecaster:
    base = default_chronos3_calibrated_config()
    return CalibratedChronosTrainable(base, backend=None, model_name=CALIBRATED_CHRONOS3_MODEL_NAME, **params)


REGISTRATIONS = (
    TrainableForecasterRegistration(
        spec=CalibratedChronosTrainable().spec,
        factory=_build_calibrated_chronos,
        codecs=(CalibratedChronosCodec(CALIBRATED_CHRONOS_MODEL_NAME),),
    ),
    TrainableForecasterRegistration(
        spec=CalibratedChronosTrainable(
            default_chronos3_calibrated_config(), model_name=CALIBRATED_CHRONOS3_MODEL_NAME
        ).spec,
        factory=_build_calibrated_chronos3,
        codecs=(CalibratedChronosCodec(CALIBRATED_CHRONOS3_MODEL_NAME),),
    ),
)
