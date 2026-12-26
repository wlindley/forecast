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
    NATIVE_QUANTILES,
    Chronos2Backend,
    Chronos2InferenceRequest,
    TorchChronos2Backend,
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
    fit_evt_conformal_tail,
    predict_tail_quantile,
)
from forecasting.trainable._series import extract_series_grid

CALIBRATED_CHRONOS_MODEL_NAME = "calibrated_chronos"
CALIBRATED_CHRONOS_MODEL_VERSION = "1"
CALIBRATED_CHRONOS_FORMAT_VERSION = "1"
DEFAULT_CHRONOS_MODEL_ID = "autogluon/chronos-2-small"
_SECONDS_PER_DAY = 86_400
_IDX_Q50 = 10
_IDX_Q95 = 19
_IDX_Q99 = 20
_SPREAD_EPS = 1e-4


@dataclass(frozen=True)
class CalibratedChronosConfig:

    model_id: str = DEFAULT_CHRONOS_MODEL_ID
    device: str = "cpu"
    train_lookback_seconds: int = 45 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 30 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    context_steps: int = 256
    calibration_origins: int = 24
    min_valid_points: int = 24
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        require_pos_int(self.context_steps, "context_steps")
        require_pos_int(self.calibration_origins, "calibration_origins")
        require_pos_int(self.min_valid_points, "min_valid_points")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")
        if not isinstance(self.use_calendar_covariates, bool):
            raise ValueError("use_calendar_covariates must be bool")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CalibratedChronosConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid CalibratedChronosConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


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
        tail_v = values[-max_steps:]
        tail_t = timestamps_utc[-max_steps:]
        return tail_v.astype(np.float32), tail_t
    n_buckets = min(max_steps, values.size // bucket_steps)
    if n_buckets <= 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    trim = n_buckets * bucket_steps
    reshaped = values[-trim:].reshape(n_buckets, bucket_steps)
    ts_tail = timestamps_utc[-trim:].reshape(n_buckets, bucket_steps)[:, -1]
    counts = np.sum(np.isfinite(reshaped), axis=1)
    sums = np.nansum(reshaped, axis=1)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return means.astype(np.float32), ts_tail


def _infer_chronos_anchor(
    backend: Chronos2Backend,
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    horizon_seconds: int,
    tz: ZoneInfo,
    config: CalibratedChronosConfig,
) -> tuple[float, float] | None:
    step_sec = _step_seconds_for_horizon(horizon_seconds)
    bucket_steps = max(1, step_sec // INTERVAL_SECONDS)
    pred_len = max(1, math.ceil(horizon_seconds / step_sec))
    target, past_ts = _downsample_grid(values, timestamps_utc, bucket_steps, config.context_steps)
    if int(np.sum(np.isfinite(target))) < config.min_valid_points:
        return None
    future_ts = int(past_ts[-1]) + np.arange(1, pred_len + 1, dtype=np.int64) * step_sec
    past_cov = build_calendar_covariates(past_ts, tz) if config.use_calendar_covariates else {}
    fut_cov = build_calendar_covariates(future_ts, tz) if config.use_calendar_covariates else {}
    req = Chronos2InferenceRequest(target, past_cov, fut_cov, pred_len, NATIVE_QUANTILES)
    q_mat = backend.predict_quantiles(req)
    row = q_mat[-1]
    q50, q95, q99 = float(row[_IDX_Q50]), float(row[_IDX_Q95]), float(row[_IDX_Q99])
    spread = max(q99 - q50, q95 - q50, _SPREAD_EPS)
    return q50, spread


class CalibratedChronosForecaster(Forecaster):

    def __init__(
        self,
        config: CalibratedChronosConfig,
        *,
        bias: float,
        tail: EvtConformalTail,
        is_cold_start: bool = False,
        backend: Chronos2Backend | None = None,
    ) -> None:
        self._config = config
        self._bias = require_finite_float(bias, "bias")
        self._tail = tail
        self._is_cold_start = is_cold_start
        self._backend = TorchChronos2Backend(config.model_id, config.device) if backend is None else backend
        self._spec = ForecasterSpec(
            name=CALIBRATED_CHRONOS_MODEL_NAME,
            version=CALIBRATED_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Multi-scale Chronos-2/3 adapter with trained residual EVT-conformal calibration.",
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
            "is_cold_start": self._is_cold_start,
        }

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
            self._backend, grid.values, grid.timestamps_utc, h_eff, ZoneInfo(context.timezone), self._config
        )
        if anchor is None:
            return None
        q50, spread = anchor
        z_q = predict_tail_quantile(self._tail, request.target_quantile)
        pred_kw = (q50 + self._bias * spread + z_q * spread) * grid.scale
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version,
            (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness))),
        )


def _sample_series_scores(
    ctx: ForecastContext, backend: Chronos2Backend, h_steps: int, horizon_seconds: int,
    per_series: int, config: CalibratedChronosConfig, scores: list[float], ts_list: list[int],
) -> None:
    grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
    if grid.values.size <= h_steps + config.min_valid_points:
        return
    tz = ZoneInfo(ctx.timezone)
    lo, hi = config.min_valid_points, grid.values.size - h_steps - 1
    for idx in np.unique(np.linspace(lo, hi, num=min(per_series, hi - lo + 1), dtype=np.intp)):
        fut = float(grid.values[idx + h_steps])
        if not math.isfinite(fut):
            continue
        anchor = _infer_chronos_anchor(
            backend, grid.values[: idx + 1], grid.timestamps_utc[: idx + 1], horizon_seconds, tz, config
        )
        if anchor is not None:
            scores.append((fut - anchor[0]) / anchor[1])
            ts_list.append(int(grid.timestamps_utc[idx]))


def _sample_calibration_scores(
    contexts: Sequence[ForecastContext], backend: Chronos2Backend, horizon_seconds: int, config: CalibratedChronosConfig,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    h_steps = max(1, horizon_seconds // INTERVAL_SECONDS)
    scores: list[float] = []
    ts_list: list[int] = []
    per_series = max(2, config.calibration_origins // max(len(contexts), 1))
    for ctx in contexts:
        _sample_series_scores(ctx, backend, h_steps, horizon_seconds, per_series, config, scores, ts_list)
    return np.asarray(scores, dtype=np.float64), np.asarray(ts_list, dtype=np.int64)


class CalibratedChronosTrainable(TrainableForecaster):

    def __init__(
        self,
        config: CalibratedChronosConfig | None = None,
        *,
        backend: Chronos2Backend | None = None,
        **overrides: object,
    ) -> None:
        base = CalibratedChronosConfig() if config is None else config
        self._config = CalibratedChronosConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._backend = TorchChronos2Backend(self._config.model_id, self._config.device) if backend is None else backend
        self._spec = ForecasterSpec(
            name=CALIBRATED_CHRONOS_MODEL_NAME,
            version=CALIBRATED_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Multi-scale Chronos-2/3 adapter with trained residual EVT-conformal calibration.",
            compute_tier=ComputeTier.HEAVY,
        )
        self._train_history = HistorySpec(lookback_seconds=self._config.train_lookback_seconds)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(
            training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile
        )
        scores, ts_arr = _sample_calibration_scores(contexts, self._backend, horizon_seconds, self._config)
        if scores.size < 4:
            return CalibratedChronosForecaster(
                self._config, bias=0.0, tail=cold_start_tail(1.0), is_cold_start=True, backend=self._backend
            )
        bias = float(np.median(scores))
        tail = fit_evt_conformal_tail(scores - bias, ts_arr, cluster_gap_seconds=horizon_seconds)
        return CalibratedChronosForecaster(
            self._config, bias=bias, tail=tail, is_cold_start=False, backend=self._backend
        )


class CalibratedChronosCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CALIBRATED_CHRONOS_MODEL_NAME

    @property
    def model_version(self) -> str:
        return CALIBRATED_CHRONOS_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return CALIBRATED_CHRONOS_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, CalibratedChronosForecaster):
            raise TypeError(f"Expected CalibratedChronosForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> CalibratedChronosForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid CalibratedChronosForecaster payload")
        return CalibratedChronosForecaster(
            config=CalibratedChronosConfig.from_dict(data["config"]),
            bias=require_finite_float(data["bias"], "bias"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_calibrated_chronos(params: Mapping[str, object]) -> TrainableForecaster:
    return CalibratedChronosTrainable(None, backend=None, **params) if params else CalibratedChronosTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=CalibratedChronosTrainable().spec,
    factory=_build_calibrated_chronos,
    codecs=(CalibratedChronosCodec(),),
)
