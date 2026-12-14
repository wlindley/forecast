from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import numpy as np

from forecasting.baselines._timestral_math import (
    TIMESTRAL_QUANTILE_LEVELS,
    TimestralBackend,
    TimestralInferenceInput,
    TimestralQuantileForecast,
)

_INSTALL_HINT = (
    "TimestralForecaster requires optional dependencies 'torch' and 'timestral' "
    "(install with: pip install torch git+https://github.com/mistralai/timestral.git)."
)


def timestral_dependencies_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("timestral") is not None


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


class LazyTimestralBackend(TimestralBackend):

    def __init__(self) -> None:
        self._models: dict[tuple[str, str, bool], Any] = {}

    def _load_runtime(self) -> tuple[Any, Any]:
        try:
            torch_mod = importlib.import_module("torch")
            timestral_mod = importlib.import_module("timestral")
        except ImportError as exc:
            raise ImportError(_INSTALL_HINT) from exc
        return torch_mod, timestral_mod

    def _get_model(self, timestral_mod: Any, inputs: TimestralInferenceInput) -> Any:
        key = (inputs.model_id, inputs.device, inputs.local_files_only)
        model = self._models.get(key)
        if model is None:
            model = timestral_mod.TimestralForecaster.from_pretrained(
                inputs.model_id, device=inputs.device, local_files_only=inputs.local_files_only
            )
            self._models[key] = model
        return model

    def predict_quantiles(self, inputs: TimestralInferenceInput) -> TimestralQuantileForecast:
        torch_mod, timestral_mod = self._load_runtime()
        model = self._get_model(timestral_mod, inputs)
        ctx_batch = inputs.context_values[np.newaxis, np.newaxis, :]
        past_batch = None if inputs.past_covariates is None else inputs.past_covariates[np.newaxis, :, :]
        known_batch = None if inputs.known_covariates is None else inputs.known_covariates[np.newaxis, :, :]
        with torch_mod.inference_mode():
            fc = model.forecast(
                ctx_batch,
                prediction_length=inputs.prediction_length,
                past_covariates=past_batch,
                known_covariates=known_batch,
            )
        return extract_horizon_quantiles(fc, inputs.prediction_length)
