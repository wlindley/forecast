from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json

import numpy as np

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
    LazyChronos2Backend,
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
DEFAULT_CHRONOS2_MODEL_ID = "amazon/chronos-2-small"
DEFAULT_LOOKBACK_SECONDS = MAX_CONTEXT_STEPS * INTERVAL_SECONDS

_OPTIONAL_DEPS: tuple[str, ...] = ("torch", "chronos")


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
            backend if backend is not None else LazyChronos2Backend(self._config.model_id, self._config.device)
        )
        self._spec = ForecasterSpec(
            name=CHRONOS2_MODEL_NAME,
            version=CHRONOS2_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-shot Amazon Chronos-2 small TSFM with local calendar covariates and Student-t tail extrapolation.",
            optional_dependencies=_OPTIONAL_DEPS,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> Chronos2Config:
        return self._config

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        if request.origin_utc - latest.timestamp_utc > self._config.max_staleness_seconds:
            return None
        dense = context.target.as_dense_grid()[-MAX_CONTEXT_STEPS:]
        target = np.asarray([np.nan if pt.load_kw is None else pt.load_kw for pt in dense], dtype=np.float32)
        if int(np.isfinite(target).sum()) < self._config.min_valid_points:
            return None
        inf_req = Chronos2InferenceRequest(target, {}, {}, request.horizon_steps, NATIVE_QUANTILES)
        q_matrix = coerce_quantile_matrix(
            self._backend.predict_quantiles(inf_req), inf_req.prediction_length, len(NATIVE_QUANTILES)
        )
        pred_kw, _ = extrapolate_quantile(np.maximum.accumulate(q_matrix[-1]), request.target_quantile, self._config.tail_df)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version,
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
