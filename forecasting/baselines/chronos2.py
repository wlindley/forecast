from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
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
    extrapolate_quantile,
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

CHRONOS2_MODEL_NAME = "chronos2_small"
CHRONOS2_MODEL_VERSION = "1"
MAX_NATIVE_HORIZON_SECONDS = 24 * 3600
CHRONOS2_FORMAT_VERSION = "1"
DEFAULT_CHRONOS2_MODEL_ID = "autogluon/chronos-2-small"
DEFAULT_CONTEXT_STEPS = 512
DEFAULT_LOOKBACK_SECONDS = DEFAULT_CONTEXT_STEPS * INTERVAL_SECONDS

_IDX_Q50 = 10
_IDX_Q95 = 19
_IDX_Q99 = 20

__all__ = [
    "CHRONOS2_FORMAT_VERSION",
    "CHRONOS2_MODEL_NAME",
    "CHRONOS2_MODEL_VERSION",
    "DEFAULT_CHRONOS2_MODEL_ID",
    "DEFAULT_CONTEXT_STEPS",
    "DEFAULT_LOOKBACK_SECONDS",
    "MAX_NATIVE_HORIZON_SECONDS",
    "REGISTRATION",
    "Chronos2Backend",
    "Chronos2Codec",
    "Chronos2Config",
    "Chronos2Forecaster",
    "Chronos2InferenceRequest",
]


@dataclass(frozen=True)
class Chronos2Config:

    model_id: str = DEFAULT_CHRONOS2_MODEL_ID
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    max_staleness_seconds: int = 3600
    min_valid_points: int = 24
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True
    tail_df: float = 15.0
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
            model_label="Chronos-2",
        )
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
            compute_tier=ComputeTier.HEAVY,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> Chronos2Config:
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
            ("q50_kw", f"{float(horizon_q[_IDX_Q50]) * prepared.scale:.6f}"),
            ("q95_kw", f"{float(horizon_q[_IDX_Q95]) * prepared.scale:.6f}"),
            ("q99_kw", f"{float(horizon_q[_IDX_Q99]) * prepared.scale:.6f}"),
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
            self._backend.predict_quantiles(inf_req), inf_req.prediction_length, len(NATIVE_QUANTILES), label="Chronos-2"
        )
        horizon_q = np.maximum.accumulate(q_matrix[-1])
        pred_norm, tail_mode = extrapolate_quantile(horizon_q, request.target_quantile, cfg.tail_df)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_norm * prepared.scale, self._spec.name, self._spec.version,
            self._format_metadata(prepared, horizon_q, tail_mode),
        )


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
