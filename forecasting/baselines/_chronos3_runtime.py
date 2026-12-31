from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chronos import Chronos3Pipeline
import numpy as np
from numpy.typing import NDArray
import torch

from forecast_common.validation import require_non_empty_str
from forecasting.baselines._chronos_shared import (
    ChronosBackend,
    ChronosInferenceRequest,
    build_pipeline_item,
    coerce_quantile_matrix,
)

DEFAULT_CHRONOS3_MODEL_ID = "amazon/chronos-3-tiny"
MAX_CONTEXT_STEPS = 32_768
MAX_NATIVE_PREDICTION_STEPS = 1024
NATIVE_QUANTILES: tuple[float, ...] = (
    0.001,
    0.005,
    *(round(i * 0.01, 2) for i in range(1, 100)),
    0.995,
    0.999,
)
_NATIVE_QUANTILES_ARR = np.asarray(NATIVE_QUANTILES, dtype=np.float64)
IDX_Q50 = 51
IDX_Q95 = 96
IDX_Q99 = 100
IDX_Q999 = 102

Chronos3InferenceRequest = ChronosInferenceRequest


class Chronos3Backend(ChronosBackend):
    pass


def _default_load_pipeline(model_id: str, device: str) -> Any:
    return Chronos3Pipeline.from_pretrained(model_id, device_map=device)


class TorchChronos3Backend(Chronos3Backend):

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        *,
        symmetric_averaging: bool = False,
        load_pipeline: Callable[[str, str], Any] = _default_load_pipeline,
    ) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)
        if not isinstance(symmetric_averaging, bool):
            raise ValueError(f"symmetric_averaging must be bool, got {symmetric_averaging!r}")
        self._symmetric_averaging = symmetric_averaging
        self._load_pipeline = load_pipeline
        self._pipeline: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    @property
    def symmetric_averaging(self) -> bool:
        return self._symmetric_averaging

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            pipeline = self._load_pipeline(self._model_id, self._device)
            pipeline.text_encoder = None
            self._pipeline = pipeline
        return self._pipeline

    def predict_quantiles(self, request: ChronosInferenceRequest) -> NDArray[np.float64]:
        pipeline = self._get_pipeline()
        item = build_pipeline_item(request)
        with torch.inference_mode():
            result = pipeline.predict_quantiles(
                [item],
                prediction_length=request.prediction_length,
                quantile_levels=list(request.quantile_levels),
                cross_learning=False,
                limit_prediction_length=True,
                symmetric_averaging=self._symmetric_averaging,
                trend_differencing=False,
                context_upsampling=False,
                clip_nonnegative=False,
                snap_integers=False,
            )
        raw_quantiles = result[0] if isinstance(result, tuple) else result
        return coerce_quantile_matrix(
            raw_quantiles, request.prediction_length, len(request.quantile_levels), label="Chronos-3"
        )


def resolve_native_quantile(
    native_values: NDArray[np.float64], target_quantile: float
) -> tuple[float, str]:
    if native_values.shape != (len(NATIVE_QUANTILES),) or not np.isfinite(native_values).all():
        raise ValueError(f"Expected {len(NATIVE_QUANTILES)} finite native quantile values")
    q_vals = np.maximum.accumulate(native_values)
    if target_quantile > NATIVE_QUANTILES[-1]:
        return float(q_vals[-1]), "clamped_upper"
    if target_quantile < NATIVE_QUANTILES[0]:
        return float(q_vals[0]), "clamped_lower"
    nearest_idx = int(np.argmin(np.abs(_NATIVE_QUANTILES_ARR - target_quantile)))
    if abs(NATIVE_QUANTILES[nearest_idx] - target_quantile) <= 1e-12:
        return float(q_vals[nearest_idx]), "native"
    return float(np.interp(target_quantile, _NATIVE_QUANTILES_ARR, q_vals)), "interpolated"


__all__ = [
    "DEFAULT_CHRONOS3_MODEL_ID",
    "IDX_Q50",
    "IDX_Q95",
    "IDX_Q99",
    "IDX_Q999",
    "MAX_CONTEXT_STEPS",
    "MAX_NATIVE_PREDICTION_STEPS",
    "NATIVE_QUANTILES",
    "Chronos3Backend",
    "Chronos3InferenceRequest",
    "TorchChronos3Backend",
    "resolve_native_quantile",
]
