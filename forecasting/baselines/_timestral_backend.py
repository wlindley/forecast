from __future__ import annotations

from collections.abc import Callable, Sequence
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


def extract_horizon_quantiles_batch(
    forecast_obj: Any, batch_size: int, prediction_length: int
) -> list[TimestralQuantileForecast]:
    raw_quantiles = getattr(forecast_obj, "quantiles", forecast_obj)
    quantiles = np.asarray(raw_quantiles, dtype=np.float64)
    if quantiles.ndim != 4 or quantiles.shape[0] < batch_size or quantiles.shape[2] < prediction_length:
        raise ValueError(
            f"Expected 4D quantiles tensor (B>={batch_size}, V, H>={prediction_length}, Q), got shape {quantiles.shape}"
        )
    raw_levels = getattr(forecast_obj, "quantile_levels", TIMESTRAL_QUANTILE_LEVELS)
    levels = tuple(float(q) for q in raw_levels)
    return [
        TimestralQuantileForecast(levels, tuple(float(v) for v in quantiles[i, 0, prediction_length - 1, :]))
        for i in range(batch_size)
    ]


def extract_horizon_quantiles(forecast_obj: Any, prediction_length: int) -> TimestralQuantileForecast:
    return extract_horizon_quantiles_batch(forecast_obj, 1, prediction_length)[0]


def _default_load_model(model_id: str, device: str, local_files_only: bool) -> Any:
    return timestral.TimestralForecaster.from_pretrained(
        model_id, device=device, local_files_only=local_files_only
    )


def _batch_key(inp: TimestralInferenceInput) -> tuple[object, ...]:
    return (
        inp.model_id, inp.device, inp.local_files_only, inp.prediction_length,
        inp.context_values.shape,
        None if inp.past_covariates is None else inp.past_covariates.shape,
        None if inp.known_covariates is None else inp.known_covariates.shape,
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
        return self.predict_quantiles_batch((inputs,))[0]

    def _run_group(self, group: Sequence[TimestralInferenceInput]) -> list[TimestralQuantileForecast]:
        first = group[0]
        model = self._get_model(first)
        ctx_batch = np.stack([g.context_values for g in group], axis=0)[:, np.newaxis, :]
        past_batch = None if first.past_covariates is None else np.stack([g.past_covariates for g in group if g.past_covariates is not None], axis=0)
        known_batch = None if first.known_covariates is None else np.stack([g.known_covariates for g in group if g.known_covariates is not None], axis=0)
        with torch.inference_mode():
            fc = model.forecast(
                ctx_batch,
                prediction_length=first.prediction_length,
                past_covariates=past_batch,
                known_covariates=known_batch,
            )
        return extract_horizon_quantiles_batch(fc, len(group), first.prediction_length)

    def predict_quantiles_batch(
        self, inputs_batch: Sequence[TimestralInferenceInput]
    ) -> list[TimestralQuantileForecast]:
        if not inputs_batch:
            return []
        results: list[TimestralQuantileForecast | None] = [None] * len(inputs_batch)
        groups: dict[tuple[object, ...], list[int]] = {}
        for idx, inp in enumerate(inputs_batch):
            groups.setdefault(_batch_key(inp), []).append(idx)
        for indices in groups.values():
            preds = self._run_group([inputs_batch[i] for i in indices])
            for idx, pred in zip(indices, preds):
                results[idx] = pred
        return [r for r in results if r is not None]
