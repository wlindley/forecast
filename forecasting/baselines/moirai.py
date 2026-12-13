from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
import json
import math

from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_param_keys,
    validate_predict_inputs,
)
from forecasting.baselines._moirai_backend import (
    DEFAULT_MOIRAI_MODEL_ID,
    DEFAULT_MOIRAI_QUANTILES,
    MOIRAI_OPTIONAL_DEPENDENCIES,
    MoiraiBackend,
    Uni2tsMoiraiBackend,
)
from forecasting.baselines._moirai_math import (
    DEFAULT_CONTEXT_STEPS,
    DEFAULT_TAIL_DF,
    MoiraiConfig,
    PreparedGrid,
    prepare_dense_grid,
    resolve_target_quantile,
    validate_backend_quantiles,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
)

MOIRAI_MODEL_NAME = "moirai_2_small"
MOIRAI_MODEL_VERSION = "1"
MOIRAI_FORMAT_VERSION = "1"
MOIRAI_CODEC_SCHEMA_VERSION = 1

_CODEC_KEYS = frozenset({"schema_version", "config"})
_PARAM_KEYS = frozenset(f.name for f in fields(MoiraiConfig))

__all__ = [
    "DEFAULT_CONTEXT_STEPS",
    "DEFAULT_MOIRAI_MODEL_ID",
    "DEFAULT_MOIRAI_QUANTILES",
    "DEFAULT_TAIL_DF",
    "MOIRAI_CODEC_SCHEMA_VERSION",
    "MOIRAI_FORMAT_VERSION",
    "MOIRAI_MODEL_NAME",
    "MOIRAI_MODEL_VERSION",
    "MOIRAI_OPTIONAL_DEPENDENCIES",
    "MoiraiBackend",
    "MoiraiCodec",
    "MoiraiConfig",
    "MoiraiForecaster",
    "REGISTRATION",
    "Uni2tsMoiraiBackend",
    "resolve_target_quantile",
]


class MoiraiForecaster(Forecaster):

    def __init__(
        self,
        config: MoiraiConfig | None = None,
        *,
        backend: MoiraiBackend | None = None,
        **kwargs: object,
    ) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword overrides, not both")
        if config is not None and not isinstance(config, MoiraiConfig):
            raise TypeError(f"config must be MoiraiConfig, got {type(config).__name__}")
        if backend is not None and not isinstance(backend, MoiraiBackend):
            raise TypeError(f"backend must be MoiraiBackend, got {type(backend).__name__}")
        self._config = config if config is not None else MoiraiConfig(**kwargs)  # type: ignore[arg-type]
        self._backend: MoiraiBackend = backend if backend is not None else Uni2tsMoiraiBackend()
        self._spec = ForecasterSpec(
            name=MOIRAI_MODEL_NAME,
            version=MOIRAI_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.context_steps * INTERVAL_SECONDS),
            description="Zero-shot Moirai 2.0 Small (11M) CPU foundation model with Student-t upper-tail extrapolation.",
            optional_dependencies=MOIRAI_OPTIONAL_DEPENDENCIES,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> MoiraiConfig:
        return self._config

    def _build_forecast(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        predicted_kw: float,
        grid: PreparedGrid,
        tail_mode: str,
    ) -> Forecast:
        meta = (
            ("source_timestamp_utc", str(grid.latest_timestamp_utc)),
            ("staleness_seconds", str(grid.staleness_seconds)),
            ("context_steps", str(int(grid.series.size))),
            ("valid_points", str(grid.valid_points)),
            ("tail_mode", tail_mode),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, meta,
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        grid = prepare_dense_grid(context, request, self._config)
        if grid is None:
            return None
        raw_levels, raw_values = self._backend.predict_quantiles(
            grid.series, request.horizon_steps, model_id=self._config.model_id, context_length=int(grid.series.size),
        )
        validated = validate_backend_quantiles(raw_levels, raw_values)
        if validated is None:
            return None
        z_pred, tail_mode = resolve_target_quantile(
            validated[0], validated[1], request.target_quantile, self._config.tail_df
        )
        predicted_kw = z_pred * grid.scale
        if not math.isfinite(predicted_kw):
            return None
        return self._build_forecast(context, request, predicted_kw, grid, tail_mode)


class MoiraiCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return MOIRAI_MODEL_NAME

    @property
    def model_version(self) -> str:
        return MOIRAI_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return MOIRAI_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, MoiraiForecaster):
            raise TypeError(f"Expected MoiraiForecaster, got {type(forecaster).__name__}")
        payload = {"schema_version": MOIRAI_CODEC_SCHEMA_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> MoiraiForecaster:
        del manifest
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid UTF-8 JSON payload for MoiraiForecaster: {exc}") from exc
        if not isinstance(data, dict) or set(data) != _CODEC_KEYS:
            raise ValueError(f"Invalid MoiraiForecaster payload keys: {data!r}")
        if data["schema_version"] != MOIRAI_CODEC_SCHEMA_VERSION:
            raise ValueError(f"Unsupported MoiraiCodec schema_version: {data['schema_version']!r}")
        return MoiraiForecaster(config=MoiraiConfig.from_dict(data["config"]))


def _build_moirai(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, _PARAM_KEYS, MOIRAI_MODEL_NAME)
    return MoiraiForecaster(config=MoiraiConfig(**params))  # type: ignore[arg-type]


REGISTRATION = DirectForecasterRegistration(
    spec=MoiraiForecaster().spec,
    factory=_build_moirai,
    codecs=(MoiraiCodec(),),
)
