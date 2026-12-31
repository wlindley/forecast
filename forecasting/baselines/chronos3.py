from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.baselines._chronos3_runtime import (
    DEFAULT_CHRONOS3_MODEL_ID,
    IDX_Q50,
    IDX_Q95,
    IDX_Q99,
    IDX_Q999,
    MAX_CONTEXT_STEPS,
    NATIVE_QUANTILES,
    Chronos3Backend,
    Chronos3InferenceRequest,
    TorchChronos3Backend,
    resolve_native_quantile,
)
from forecasting.baselines._chronos_shared import (
    PreparedChronosContext,
    build_inference_request,
    check_chronos_can_predict,
    coerce_quantile_matrix,
    prepare_chronos_context,
    validate_chronos_common_config,
)
from forecasting.models import (
    ArtifactManifest,
    ComputeTier,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
)

CHRONOS3_MODEL_NAME = "chronos3_tiny"
CHRONOS3_MODEL_VERSION = "1"
CHRONOS3_FORMAT_VERSION = "1"
MAX_NATIVE_HORIZON_SECONDS = 24 * 3600
DEFAULT_CONTEXT_STEPS = 2016
DEFAULT_LOOKBACK_SECONDS = DEFAULT_CONTEXT_STEPS * INTERVAL_SECONDS

__all__ = [
    "CHRONOS3_FORMAT_VERSION",
    "CHRONOS3_MODEL_NAME",
    "CHRONOS3_MODEL_VERSION",
    "DEFAULT_CHRONOS3_MODEL_ID",
    "DEFAULT_CONTEXT_STEPS",
    "DEFAULT_LOOKBACK_SECONDS",
    "MAX_NATIVE_HORIZON_SECONDS",
    "REGISTRATION",
    "Chronos3Backend",
    "Chronos3Codec",
    "Chronos3Config",
    "Chronos3Forecaster",
    "Chronos3InferenceRequest",
]


@dataclass(frozen=True)
class Chronos3Config:

    model_id: str = DEFAULT_CHRONOS3_MODEL_ID
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    max_staleness_seconds: int = 3600
    min_valid_points: int = 24
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True
    symmetric_averaging: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        validate_chronos_common_config(
            model_id=self.model_id,
            device=self.device,
            lookback_seconds=self.lookback_seconds,
            max_context_steps=MAX_CONTEXT_STEPS,
            max_staleness_seconds=self.max_staleness_seconds,
            min_valid_points=self.min_valid_points,
            normalize_by_active_entities=self.normalize_by_active_entities,
            use_calendar_covariates=self.use_calendar_covariates,
            model_label="Chronos-3",
        )
        if not isinstance(self.symmetric_averaging, bool):
            raise ValueError(f"symmetric_averaging must be bool, got {self.symmetric_averaging!r}")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Chronos3Config:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid Chronos3Config keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


def _resolve_config(config: Chronos3Config | None, overrides: Mapping[str, object]) -> Chronos3Config:
    if config is not None and not isinstance(config, Chronos3Config):
        raise TypeError(f"config must be Chronos3Config or None, got {type(config).__name__}")
    base = Chronos3Config() if config is None else config
    if not overrides:
        return base
    unknown = set(overrides) - {f.name for f in fields(Chronos3Config)}
    if unknown:
        raise ValueError(f"Unknown Chronos3Config parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return Chronos3Config.from_dict(merged)


class Chronos3Forecaster(Forecaster):

    def __init__(
        self,
        config: Chronos3Config | None = None,
        *,
        backend: Chronos3Backend | None = None,
        **overrides: object,
    ) -> None:
        if backend is not None and not isinstance(backend, Chronos3Backend):
            raise TypeError(f"backend must be Chronos3Backend or None, got {type(backend).__name__}")
        self._config = _resolve_config(config, overrides)
        self._backend: Chronos3Backend = (
            backend
            if backend is not None
            else TorchChronos3Backend(
                self._config.model_id,
                self._config.device,
                symmetric_averaging=self._config.symmetric_averaging,
            )
        )
        self._spec = ForecasterSpec(
            name=CHRONOS3_MODEL_NAME,
            version=CHRONOS3_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-shot Amazon Chronos-3 tiny TSFM with 7-day context, local calendar covariates, and native q=0.999 quantiles.",
            compute_tier=ComputeTier.HEAVY,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> Chronos3Config:
        return self._config

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        return check_chronos_can_predict(
            horizon_seconds,
            available_history_seconds=available_history_seconds,
            max_native_horizon_seconds=MAX_NATIVE_HORIZON_SECONDS,
            min_valid_points=self._config.min_valid_points,
        )

    def _format_metadata(
        self, prepared: PreparedChronosContext, horizon_q: NDArray[np.float64], tail_mode: str
    ) -> tuple[tuple[str, str], ...]:
        return (
            ("context_steps", str(prepared.target.size)),
            ("model_id", self._config.model_id),
            ("q50_kw", f"{float(horizon_q[IDX_Q50]) * prepared.scale:.6f}"),
            ("q95_kw", f"{float(horizon_q[IDX_Q95]) * prepared.scale:.6f}"),
            ("q99_kw", f"{float(horizon_q[IDX_Q99]) * prepared.scale:.6f}"),
            ("q999_kw", f"{float(horizon_q[IDX_Q999]) * prepared.scale:.6f}"),
            ("staleness_seconds", str(prepared.staleness_seconds)),
            ("tail_mode", tail_mode),
            ("valid_points", str(prepared.valid_count)),
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        cfg = self._config
        prepared = prepare_chronos_context(
            context, request,
            lookback_seconds=cfg.lookback_seconds, max_context_steps=MAX_CONTEXT_STEPS,
            max_staleness_seconds=cfg.max_staleness_seconds, min_valid_points=cfg.min_valid_points,
            normalize_by_active_entities=cfg.normalize_by_active_entities,
        )
        if prepared is None:
            return None
        inf_req = build_inference_request(
            prepared, context, request,
            use_calendar_covariates=cfg.use_calendar_covariates, quantile_levels=NATIVE_QUANTILES,
        )
        q_matrix = coerce_quantile_matrix(
            self._backend.predict_quantiles(inf_req), inf_req.prediction_length, len(NATIVE_QUANTILES), label="Chronos-3"
        )
        horizon_q = np.maximum.accumulate(q_matrix[-1])
        pred_norm, tail_mode = resolve_native_quantile(horizon_q, request.target_quantile)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_norm * prepared.scale, self._spec.name, self._spec.version,
            self._format_metadata(prepared, horizon_q, tail_mode),
        )


class Chronos3Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CHRONOS3_MODEL_NAME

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
            raise ValueError(
                f"Unsupported Chronos3Codec format_version {manifest.format_version!r}, expected {CHRONOS3_FORMAT_VERSION!r}"
            )
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != CHRONOS3_FORMAT_VERSION:
            raise ValueError(f"Invalid Chronos3Forecaster payload envelope: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid Chronos3Forecaster config payload: {raw_cfg!r}")
        return Chronos3Forecaster(config=Chronos3Config.from_dict(raw_cfg))


def _build_chronos3(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return Chronos3Forecaster()
    return Chronos3Forecaster(config=_resolve_config(None, params))


REGISTRATION = DirectForecasterRegistration(
    spec=Chronos3Forecaster().spec,
    factory=_build_chronos3,
    codecs=(Chronos3Codec(),),
)
