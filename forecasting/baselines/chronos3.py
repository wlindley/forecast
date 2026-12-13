from __future__ import annotations

from collections.abc import Mapping
import json
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.base import DirectForecasterRegistration, Forecaster, ForecasterCodec, validate_predict_inputs
from forecasting.baselines._chronos3_backend import (
    CHRONOS3_NATIVE_QUANTILES, DEFAULT_DEVICE, DEFAULT_MODEL_ID,
    Chronos3Backend, TorchChronos3Backend, is_chronos3_available, normalize_quantile_output,
)
from forecasting.baselines._chronos3_features import (
    DEFAULT_LOOKBACK_SECONDS, DEFAULT_MAX_STALENESS_SECONDS, DEFAULT_MIN_VALID_POINTS,
    MAX_CONTEXT_STEPS, MAX_LOOKBACK_SECONDS, Chronos3Config,
    build_calendar_covariates, extract_scalar_prediction, materialize_target_grid,
    resolve_config, resolve_quantile_plan,
)
from forecasting.models import ArtifactManifest, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistorySpec

CHRONOS3_TINY_MODEL_NAME = "chronos3_tiny"
CHRONOS3_MODEL_VERSION = "1"
CHRONOS3_FORMAT_VERSION = "1"

__all__ = [
    "CHRONOS3_FORMAT_VERSION", "CHRONOS3_MODEL_VERSION", "CHRONOS3_NATIVE_QUANTILES", "CHRONOS3_TINY_MODEL_NAME",
    "DEFAULT_DEVICE", "DEFAULT_LOOKBACK_SECONDS", "DEFAULT_MAX_STALENESS_SECONDS", "DEFAULT_MIN_VALID_POINTS",
    "DEFAULT_MODEL_ID", "MAX_CONTEXT_STEPS", "MAX_LOOKBACK_SECONDS", "REGISTRATION",
    "Chronos3Backend", "Chronos3Codec", "Chronos3Config", "Chronos3Forecaster",
    "TorchChronos3Backend", "is_chronos3_available", "normalize_quantile_output",
]


class Chronos3Forecaster(Forecaster):

    def __init__(
        self,
        config: Chronos3Config | None = None,
        *,
        backend: Chronos3Backend | None = None,
        **overrides: object,
    ) -> None:
        self._config = resolve_config(config, overrides)
        if backend is not None and not isinstance(backend, Chronos3Backend):
            raise TypeError(f"backend must implement Chronos3Backend, got {type(backend).__name__}")
        self._backend: Chronos3Backend = (
            backend if backend is not None else TorchChronos3Backend(self._config.model_id, self._config.device)
        )
        self._spec = ForecasterSpec(
            name=CHRONOS3_TINY_MODEL_NAME,
            version=CHRONOS3_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description=(
                "Zero-shot Chronos-3 Tiny (25M) quantile forecaster with local calendar covariates "
                '(optional: pip install torch "chronos-forecasting>=3.0").'
            ),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> Chronos3Config:
        return self._config

    @property
    def backend(self) -> Chronos3Backend:
        return self._backend

    def _run_inference(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        past_ts: NDArray[np.int64],
        target: NDArray[np.float64],
        scale: float,
    ) -> tuple[float, str] | None:
        h_steps = request.horizon_steps
        past_cov, future_cov = self._calendar_covariates(past_ts, request.origin_utc, h_steps, context.timezone)
        levels, weight, q_mode = resolve_quantile_plan(request.target_quantile)
        q_preds = self._backend.predict_quantiles(
            target, past_cov, future_cov, prediction_length=h_steps, quantile_levels=levels
        )
        predicted_kw = extract_scalar_prediction(q_preds, h_steps, len(levels), weight, scale)
        return (predicted_kw, q_mode) if predicted_kw is not None else None

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        past_ts, target, valid_count = materialize_target_grid(
            context, request.origin_utc, self._config.max_context_steps, self._config.normalize_by_active_entities
        )
        if valid_count < self._config.min_valid_points:
            return None
        scale = float(latest.active_entities) if self._config.normalize_by_active_entities else 1.0
        result = self._run_inference(context, request, past_ts, target, scale)
        if result is None:
            return None
        predicted_kw, q_mode = result
        metadata = (
            ("model_id", self._config.model_id),
            ("context_steps", str(target.size)),
            ("valid_points", str(valid_count)),
            ("staleness_seconds", str(staleness)),
            ("quantile_mode", q_mode),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=metadata,
        )

    def _calendar_covariates(
        self, past_ts: NDArray[np.int64], origin_utc: int, h_steps: int, tz_name: str
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
        if not self._config.use_calendar_covariates:
            return {}, {}
        tz = ZoneInfo(tz_name)
        future_ts = origin_utc + np.arange(1, h_steps + 1, dtype=np.int64) * INTERVAL_SECONDS
        return build_calendar_covariates(past_ts, tz), build_calendar_covariates(future_ts, tz)


class Chronos3Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CHRONOS3_TINY_MODEL_NAME

    @property
    def model_version(self) -> str:
        return CHRONOS3_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return CHRONOS3_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, Chronos3Forecaster):
            raise TypeError(f"Expected Chronos3Forecaster, got {type(forecaster).__name__}")
        envelope = {"format_version": CHRONOS3_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(envelope, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> Chronos3Forecaster:
        if manifest.format_version != CHRONOS3_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid UTF-8 JSON Chronos3Forecaster payload") from exc
        if not isinstance(data, dict) or set(data) != {"format_version", "config"}:
            raise ValueError(f"Invalid Chronos3Forecaster payload: {data!r}")
        if data["format_version"] != CHRONOS3_FORMAT_VERSION:
            raise ValueError(f"Unsupported Chronos3Forecaster format_version: {data['format_version']!r}")
        if not isinstance(data["config"], dict):
            raise ValueError(f"Invalid Chronos3Forecaster config payload: {data['config']!r}")
        return Chronos3Forecaster(config=Chronos3Config.from_dict(data["config"]))


def _build_chronos3_tiny(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return Chronos3Forecaster()
    return Chronos3Forecaster(config=resolve_config(None, params))


REGISTRATION = DirectForecasterRegistration(
    spec=Chronos3Forecaster().spec,
    factory=_build_chronos3_tiny,
    codecs=(Chronos3Codec(),),
    is_available=is_chronos3_available,
)
