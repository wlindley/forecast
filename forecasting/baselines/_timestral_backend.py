from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import timestral
import torch

from forecasting.baselines._timestral_math import (
    TIMESTRAL_QUANTILE_LEVELS,
    TimestralBackend,
    TimestralInferenceInput,
    TimestralQuantileForecast,
)


def extract_horizon_quantiles(forecast_obj: Any, prediction_length: int) -> TimestralQuantileForecast:
    raw_quantiles = getattr(forecast_obj, "quantiles", forecast_obj)
    quantiles = np.asarray(raw_quantiles, dtype=np.float64)
    if quantiles.ndim != 4 or quantiles.shape[2] < prediction_length:
        raise ValueError(
            f"Expected 4D quantiles tensor (B, V, H>={prediction_length}, Q), got shape {quantiles.shape}"
        )
    step_vals = quantiles[0, 0, prediction_length - 1, :]
    raw_levels = getattr(forecast_obj, "quantile_levels", TIMESTRAL_QUANTILE_LEVELS)
    levels = tuple(float(q) for q in raw_levels)
    return TimestralQuantileForecast(levels, tuple(float(v) for v in step_vals))


def _default_load_model(model_id: str, device: str, local_files_only: bool) -> Any:
    return timestral.TimestralForecaster.from_pretrained(
        model_id, device=device, local_files_only=local_files_only
    )


class TorchTimestralBackend(TimestralBackend):

    def __init__(self, *, load_model: Callable[[str, str, bool], Any] = _default_load_model) -> None:
        self._load_model = load_model
        self._models: dict[tuple[str, str, bool], Any] = {}

    def _get_model(self, inputs: TimestralInferenceInput) -> Any:
        key = (inputs.model_id, inputs.device, inputs.local_files_only)
        model = self._models.get(key)
        if model is None:
            model = self._load_model(inputs.model_id, inputs.device, inputs.local_files_only)
            self._models[key] = model
        return model

    def predict_quantiles(self, inputs: TimestralInferenceInput) -> TimestralQuantileForecast:
        model = self._get_model(inputs)
        ctx_batch = inputs.context_values[np.newaxis, np.newaxis, :]
        past_batch = None if inputs.past_covariates is None else inputs.past_covariates[np.newaxis, :, :]
        known_batch = None if inputs.known_covariates is None else inputs.known_covariates[np.newaxis, :, :]
        with torch.inference_mode():
            fc = model.forecast(
                ctx_batch,
                prediction_length=inputs.prediction_length,
                past_covariates=past_batch,
                known_covariates=known_batch,
            )
        return extract_horizon_quantiles(fc, inputs.prediction_length)
