from __future__ import annotations

from collections.abc import Mapping, Sequence
import json

import numpy as np
from numpy.typing import NDArray

from forecasting.base import (
    DirectForecasterRegistration, Forecaster, ForecasterCodec, validate_param_keys, validate_predict_inputs,
)
from forecasting.baselines._flowstate_backend import (
    FLOWSTATE_DEFAULT_MODEL_ID, FLOWSTATE_QUANTILES, FlowStateBackend, GraniteFlowStateBackend,
)
from forecasting.baselines._flowstate_config import (
    FLOWSTATE_CONFIG_KEYS,
    FLOWSTATE_DEFAULT_CONTEXT_STEPS,
    FLOWSTATE_DEFAULT_SCALE_FACTOR,
    FLOWSTATE_DEFAULT_TAIL_DF,
    FLOWSTATE_FORMAT_VERSION,
    FLOWSTATE_MAX_CONTEXT_STEPS,
    FLOWSTATE_MAX_TAIL_DF,
    FLOWSTATE_MIN_TAIL_DF,
    FLOWSTATE_MODEL_NAME,
    FLOWSTATE_MODEL_VERSION,
    FlowStateConfig,
    resolve_flowstate_config,
)
from forecasting.baselines._flowstate_math import PreparedFlowStateGrid, extract_target_quantile, prepare_flowstate_grid
from forecasting.models import ArtifactManifest, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistorySpec

FLOWSTATE_DEFAULT_BATCH_SIZE = 8


def _build_metadata(
    config: FlowStateConfig, grid: PreparedFlowStateGrid, tail_extrapolated: bool
) -> tuple[tuple[str, str], ...]:
    return (
        ("model_id", config.model_id),
        ("context_steps", str(int(grid.values.size))),
        ("valid_steps", str(grid.valid_steps)),
        ("interpolated_steps", str(grid.interpolated_steps)),
        ("staleness_seconds", str(grid.staleness_seconds)),
        ("scale_factor", f"{config.scale_factor:.8f}"),
        ("tail_df", f"{config.tail_df:g}"),
        ("tail_extrapolated", "true" if tail_extrapolated else "false"),
        ("scale_active_entities", str(grid.scale_entities) if grid.scale_entities is not None else "none"),
    )


class FlowStateForecaster(Forecaster):

    def __init__(
        self, config: FlowStateConfig | None = None, *, backend: FlowStateBackend | None = None, **overrides: object
    ) -> None:
        self._config = resolve_flowstate_config(config, overrides)
        if backend is not None and not isinstance(backend, FlowStateBackend):
            raise TypeError(f"backend must implement FlowStateBackend, got {type(backend).__name__}")
        self._backend: FlowStateBackend = (
            backend if backend is not None else GraniteFlowStateBackend(
                model_id=self._config.model_id, revision=self._config.revision, device=self._config.device
            )
        )
        self._spec = ForecasterSpec(
            name=FLOWSTATE_MODEL_NAME, version=FLOWSTATE_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-shot Granite FlowState-r1 (18.5M) CPU TSFM with 5m scale_factor and Student-t tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FlowStateConfig:
        return self._config

    @property
    def preferred_batch_size(self) -> int:
        return FLOWSTATE_DEFAULT_BATCH_SIZE

    def _prepare_grid(self, context: ForecastContext, request: ForecastRequest) -> PreparedFlowStateGrid | None:
        validate_predict_inputs(context, request)
        cfg = self._config
        return prepare_flowstate_grid(
            context, request, context_steps=cfg.context_steps, min_valid_steps=cfg.min_valid_steps,
            max_staleness_seconds=cfg.max_staleness_seconds, max_gap_steps=cfg.max_gap_steps,
            max_missing_fraction=cfg.max_missing_fraction,
            normalize_by_active_entities=cfg.normalize_by_active_entities,
        )

    def _build_forecast(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        grid: PreparedFlowStateGrid,
        backend_out: tuple[tuple[float, ...], NDArray[np.float64]] | None,
    ) -> Forecast | None:
        if backend_out is None:
            return None
        levels, q_vals = backend_out
        raw_pred, extrapolated = extract_target_quantile(
            levels, q_vals, target_quantile=request.target_quantile, tail_df=self._config.tail_df
        )
        predicted_kw = raw_pred * grid.scale_entities if grid.scale_entities is not None else raw_pred
        return Forecast(
            series=context.series, origin_utc=request.origin_utc, horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile, predicted_kw=predicted_kw,
            model_name=self._spec.name, model_version=self._spec.version,
            metadata=_build_metadata(self._config, grid, extrapolated),
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        grid = self._prepare_grid(context, request)
        if grid is None:
            return None
        backend_out = self._backend.predict_quantiles(
            grid.values, horizon_steps=grid.effective_horizon_steps, scale_factor=self._config.scale_factor
        )
        return self._build_forecast(context, request, grid, backend_out)

    def predict_batch(
        self, items: Sequence[tuple[ForecastContext, ForecastRequest]]
    ) -> list[Forecast | None]:
        if not items:
            return []
        results: list[Forecast | None] = [None] * len(items)
        by_horizon: dict[int, list[tuple[int, ForecastContext, ForecastRequest, PreparedFlowStateGrid]]] = {}
        for idx, (context, request) in enumerate(items):
            grid = self._prepare_grid(context, request)
            if grid is not None:
                by_horizon.setdefault(grid.effective_horizon_steps, []).append((idx, context, request, grid))
        for horizon_steps, group in by_horizon.items():
            outs = self._backend.predict_quantiles_batch(
                [g[3].values for g in group], horizon_steps=horizon_steps, scale_factor=self._config.scale_factor
            )
            for (idx, context, request, grid), out in zip(group, outs):
                results[idx] = self._build_forecast(context, request, grid, out)
        return results


class FlowStateCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FLOWSTATE_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FLOWSTATE_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FLOWSTATE_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FlowStateForecaster):
            raise TypeError(f"Expected FlowStateForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": FLOWSTATE_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FlowStateForecaster:
        if manifest.format_version != FLOWSTATE_FORMAT_VERSION:
            raise ValueError(f"Unsupported FlowState manifest format_version: {manifest.format_version!r}")
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid UTF-8 JSON payload for FlowStateForecaster") from exc
        if not isinstance(data, dict) or set(data) != {"format_version", "config"}:
            raise ValueError(f"Invalid FlowStateForecaster payload structure: {data!r}")
        if data["format_version"] != FLOWSTATE_FORMAT_VERSION:
            raise ValueError(f"Unsupported FlowState payload format_version: {data['format_version']!r}")
        return FlowStateForecaster(config=FlowStateConfig.from_dict(data["config"]))


def _build_flowstate(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, FLOWSTATE_CONFIG_KEYS, FLOWSTATE_MODEL_NAME)
    return FlowStateForecaster(config=resolve_flowstate_config(None, params))


REGISTRATION = DirectForecasterRegistration(
    spec=FlowStateForecaster().spec,
    factory=_build_flowstate,
    codecs=(FlowStateCodec(),),
)

__all__ = [
    "FLOWSTATE_DEFAULT_MODEL_ID", "FLOWSTATE_DEFAULT_SCALE_FACTOR", "FLOWSTATE_DEFAULT_TAIL_DF",
    "FLOWSTATE_FORMAT_VERSION", "FLOWSTATE_MAX_CONTEXT_STEPS", "FLOWSTATE_MAX_TAIL_DF",
    "FLOWSTATE_MIN_TAIL_DF", "FLOWSTATE_MODEL_NAME", "FLOWSTATE_MODEL_VERSION",
    "FLOWSTATE_QUANTILES", "FlowStateBackend", "FlowStateCodec",
    "FlowStateConfig", "FlowStateForecaster", "GraniteFlowStateBackend", "REGISTRATION",
]
