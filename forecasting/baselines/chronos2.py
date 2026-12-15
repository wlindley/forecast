from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_pos_int,
)
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.baselines._chronos2_runtime import (
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    Chronos2Backend,
    Chronos2InferenceRequest,
    TorchChronos2Backend,
    build_calendar_covariates,
    coerce_quantile_matrix,
    extrapolate_quantile,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)

CHRONOS2_MODEL_NAME = "chronos2_small"
CHRONOS2_MODEL_VERSION = "1"
CHRONOS2_FORMAT_VERSION = "1"
DEFAULT_CHRONOS2_MODEL_ID = "autogluon/chronos-2-small"
DEFAULT_CONTEXT_STEPS = 512
DEFAULT_LOOKBACK_SECONDS = DEFAULT_CONTEXT_STEPS * INTERVAL_SECONDS
DEFAULT_CHRONOS2_BATCH_SIZE = 8

_IDX_Q50 = 10
_IDX_Q95 = 19
_IDX_Q99 = 20


@dataclass(frozen=True)
class Chronos2Config:

    model_id: str = DEFAULT_CHRONOS2_MODEL_ID
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    max_staleness_seconds: int = 3600
    min_valid_points: int = 24
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True
    tail_df: float = 4.5
    device: str = "cpu"

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        max_lb = MAX_CONTEXT_STEPS * INTERVAL_SECONDS
        if lb > max_lb:
            raise ValueError(f"lookback_seconds ({lb}) exceeds Chronos-2 context limit ({max_lb})")
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > lb:
            raise ValueError("max_staleness_seconds must be <= lookback_seconds")
        min_pts = require_pos_int(self.min_valid_points, "min_valid_points")
        if min_pts > lb // INTERVAL_SECONDS:
            raise ValueError("min_valid_points must be <= lookback_seconds // INTERVAL_SECONDS")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        if not isinstance(self.use_calendar_covariates, bool):
            raise ValueError(f"use_calendar_covariates must be bool, got {self.use_calendar_covariates!r}")
        df = require_finite_float(self.tail_df, "tail_df")
        if df <= 1.0:
            raise ValueError(f"tail_df must be > 1.0, got {df!r}")
        object.__setattr__(self, "tail_df", df)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Chronos2Config:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid Chronos2Config keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _PreparedContext:
    target: NDArray[np.float32]
    past_ts: NDArray[np.int64]
    valid_count: int
    scale: float
    staleness_seconds: int


def _resolve_config(config: Chronos2Config | None, overrides: Mapping[str, object]) -> Chronos2Config:
    if config is not None and not isinstance(config, Chronos2Config):
        raise TypeError(f"config must be Chronos2Config or None, got {type(config).__name__}")
    base = Chronos2Config() if config is None else config
    if not overrides:
        return base
    unknown = set(overrides) - {f.name for f in fields(Chronos2Config)}
    if unknown:
        raise ValueError(f"Unknown Chronos2Config parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return Chronos2Config.from_dict(merged)


def _normalize_values(
    valid: list[tuple[int, float, int]], latest_entities: int, normalize: bool
) -> tuple[NDArray[np.float64], float]:
    vals = np.fromiter((row[1] for row in valid), dtype=np.float64, count=len(valid))
    if not normalize:
        return vals, 1.0
    entities = np.fromiter((row[2] for row in valid), dtype=np.float64, count=len(valid))
    return vals / entities, float(latest_entities)


def _prepare_context(
    context: ForecastContext, request: ForecastRequest, config: Chronos2Config
) -> _PreparedContext | None:
    latest = context.target.latest_valid
    if latest is None or latest.load_kw is None:
        return None
    staleness = request.origin_utc - latest.timestamp_utc
    if staleness > config.max_staleness_seconds:
        return None
    max_steps = min(config.lookback_seconds // INTERVAL_SECONDS, MAX_CONTEXT_STEPS)
    window_start = request.origin_utc - (max_steps - 1) * INTERVAL_SECONDS
    valid = [
        (pt.timestamp_utc, pt.load_kw, pt.active_entities)
        for pt in context.target.points
        if pt.load_kw is not None and window_start <= pt.timestamp_utc <= context.as_of_utc
    ]
    if len(valid) < config.min_valid_points:
        return None
    grid_start = valid[0][0]
    n_steps = (request.origin_utc - grid_start) // INTERVAL_SECONDS + 1
    ts_arr = np.fromiter((row[0] for row in valid), dtype=np.int64, count=len(valid))
    vals, scale = _normalize_values(valid, latest.active_entities, config.normalize_by_active_entities)
    target = np.full(n_steps, np.nan, dtype=np.float32)
    target[(ts_arr - grid_start) // INTERVAL_SECONDS] = vals.astype(np.float32)
    past_ts = grid_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
    return _PreparedContext(target, past_ts, len(valid), scale, staleness)


class Chronos2Forecaster(Forecaster):

    def __init__(
        self,
        config: Chronos2Config | None = None,
        *,
        backend: Chronos2Backend | None = None,
        **overrides: object,
    ) -> None:
        if backend is not None and not isinstance(backend, Chronos2Backend):
            raise TypeError(f"backend must be Chronos2Backend or None, got {type(backend).__name__}")
        self._config = _resolve_config(config, overrides)
        self._backend: Chronos2Backend = (
            backend if backend is not None else TorchChronos2Backend(self._config.model_id, self._config.device)
        )
        self._spec = ForecasterSpec(
            name=CHRONOS2_MODEL_NAME,
            version=CHRONOS2_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-shot Amazon Chronos-2 small TSFM with local calendar covariates and Student-t tail extrapolation.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> Chronos2Config:
        return self._config

    def _build_inference_request(
        self, prepared: _PreparedContext, context: ForecastContext, request: ForecastRequest
    ) -> Chronos2InferenceRequest:
        horizon_steps = request.horizon_steps
        if self._config.use_calendar_covariates:
            tz = ZoneInfo(context.timezone)
            past_covs = build_calendar_covariates(prepared.past_ts, tz)
            future_ts = request.origin_utc + np.arange(1, horizon_steps + 1, dtype=np.int64) * INTERVAL_SECONDS
            future_covs = build_calendar_covariates(future_ts, tz)
        else:
            past_covs, future_covs = {}, {}
        return Chronos2InferenceRequest(
            target=prepared.target,
            past_covariates=past_covs,
            future_covariates=future_covs,
            prediction_length=horizon_steps,
            quantile_levels=NATIVE_QUANTILES,
        )

    def _format_metadata(
        self, prepared: _PreparedContext, horizon_q: NDArray[np.float64], tail_mode: str
    ) -> tuple[tuple[str, str], ...]:
        return (
            ("context_steps", str(prepared.target.size)),
            ("model_id", self._config.model_id),
            ("q50_kw", f"{float(horizon_q[_IDX_Q50]) * prepared.scale:.6f}"),
            ("q95_kw", f"{float(horizon_q[_IDX_Q95]) * prepared.scale:.6f}"),
            ("q99_kw", f"{float(horizon_q[_IDX_Q99]) * prepared.scale:.6f}"),
            ("staleness_seconds", str(prepared.staleness_seconds)),
            ("tail_mode", tail_mode),
            ("valid_points", str(prepared.valid_count)),
        )

    @property
    def preferred_batch_size(self) -> int:
        return DEFAULT_CHRONOS2_BATCH_SIZE

    def _build_forecast(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        prepared: _PreparedContext,
        q_matrix: NDArray[np.float64],
    ) -> Forecast:
        horizon_q = np.maximum.accumulate(q_matrix[-1])
        pred_norm, tail_mode = extrapolate_quantile(horizon_q, request.target_quantile, self._config.tail_df)
        return Forecast(
            series=context.series,
            origin_utc=request.origin_utc,
            horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile,
            predicted_kw=pred_norm * prepared.scale,
            model_name=self._spec.name,
            model_version=self._spec.version,
            metadata=self._format_metadata(prepared, horizon_q, tail_mode),
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        prepared = _prepare_context(context, request, self._config)
        if prepared is None:
            return None
        inf_req = self._build_inference_request(prepared, context, request)
        q_matrix = coerce_quantile_matrix(
            self._backend.predict_quantiles(inf_req), inf_req.prediction_length, len(NATIVE_QUANTILES)
        )
        return self._build_forecast(context, request, prepared, q_matrix)

    def predict_batch(
        self, items: Sequence[tuple[ForecastContext, ForecastRequest]]
    ) -> list[Forecast | None]:
        if not items:
            return []
        results: list[Forecast | None] = [None] * len(items)
        valid: list[tuple[int, ForecastContext, ForecastRequest, _PreparedContext, Chronos2InferenceRequest]] = []
        for idx, (context, request) in enumerate(items):
            validate_predict_inputs(context, request)
            prepared = _prepare_context(context, request, self._config)
            if prepared is not None:
                valid.append((idx, context, request, prepared, self._build_inference_request(prepared, context, request)))
        if not valid:
            return results
        q_batch = self._backend.predict_quantiles_batch([e[4] for e in valid])
        for (idx, context, request, prepared, inf_req), raw_q in zip(valid, q_batch):
            q_matrix = coerce_quantile_matrix(raw_q, inf_req.prediction_length, len(NATIVE_QUANTILES))
            results[idx] = self._build_forecast(context, request, prepared, q_matrix)
        return results


class Chronos2Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CHRONOS2_MODEL_NAME

    @property
    def model_version(self) -> str:
        return CHRONOS2_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return CHRONOS2_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, Chronos2Forecaster):
            raise TypeError(f"Expected Chronos2Forecaster, got {type(forecaster).__name__}")
        envelope = {"format_version": CHRONOS2_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(envelope, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Chronos2Forecaster:
        if manifest.format_version != CHRONOS2_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported Chronos2Codec format_version {manifest.format_version!r}, expected {CHRONOS2_FORMAT_VERSION!r}"
            )
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != CHRONOS2_FORMAT_VERSION:
            raise ValueError(f"Invalid Chronos2Forecaster payload envelope: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid Chronos2Forecaster config payload: {raw_cfg!r}")
        return Chronos2Forecaster(config=Chronos2Config.from_dict(raw_cfg))


def _build_chronos2(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return Chronos2Forecaster()
    return Chronos2Forecaster(config=_resolve_config(None, params))


REGISTRATION = DirectForecasterRegistration(
    spec=Chronos2Forecaster().spec,
    factory=_build_chronos2,
    codecs=(Chronos2Codec(),),
)
