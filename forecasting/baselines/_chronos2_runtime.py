from __future__ import annotations

from collections.abc import Callable
from typing import Any

from chronos import Chronos2Pipeline
import numpy as np
from numpy.typing import NDArray
from scipy import stats
import torch

from forecast_common.validation import require_non_empty_str
from forecasting.baselines._chronos_shared import (
    ChronosBackend,
    ChronosInferenceRequest,
    build_calendar_covariates,
    build_pipeline_item,
    coerce_quantile_matrix,
)

MAX_CONTEXT_STEPS = 8192
NATIVE_QUANTILES: tuple[float, ...] = (
    0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
)
_NATIVE_QUANTILES_ARR = np.asarray(NATIVE_QUANTILES, dtype=np.float64)
_IDX_Q01 = 0
_IDX_Q50 = 10
_IDX_Q99 = 20

Chronos2InferenceRequest = ChronosInferenceRequest


class Chronos2Backend(ChronosBackend):
    pass


def _default_load_pipeline(model_id: str, device: str) -> Any:
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device)


class TorchChronos2Backend(Chronos2Backend):

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        *,
        load_pipeline: Callable[[str, str], Any] = _default_load_pipeline,
    ) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)
        self._load_pipeline = load_pipeline
        self._pipeline: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            self._pipeline = self._load_pipeline(self._model_id, self._device)
        return self._pipeline

    def predict_quantiles(self, request: ChronosInferenceRequest) -> NDArray[np.float64]:
        pipeline = self._get_pipeline()
        item = build_pipeline_item(request)
        with torch.inference_mode():
            result = pipeline.predict_quantiles(
                [item],
                prediction_length=request.prediction_length,
                quantile_levels=list(request.quantile_levels),
            )
        raw_quantiles = result[0] if isinstance(result, tuple) else result
        return coerce_quantile_matrix(
            raw_quantiles, request.prediction_length, len(request.quantile_levels), label="Chronos-2"
        )


def _student_t_tail_scale(q_anchor: float, q_mid: float, t_anchor: float) -> float:
    return max((q_anchor - q_mid) / t_anchor, 0.0)


def extrapolate_quantile(
    native_values: NDArray[np.float64], target_quantile: float, tail_df: float
) -> tuple[float, str]:
    if native_values.shape != (len(NATIVE_QUANTILES),) or not np.isfinite(native_values).all():
        raise ValueError(f"Expected {len(NATIVE_QUANTILES)} finite native quantile values")
    q_vals = np.maximum.accumulate(native_values)
    t_99 = float(stats.t.ppf(0.99, tail_df))
    if target_quantile > NATIVE_QUANTILES[-1]:
        t_q = float(stats.t.ppf(target_quantile, tail_df))
        scale = _student_t_tail_scale(float(q_vals[_IDX_Q99]), float(q_vals[_IDX_Q50]), t_99)
        return float(q_vals[_IDX_Q99]) + scale * (t_q - t_99), "student_t_upper"
    if target_quantile < NATIVE_QUANTILES[0]:
        t_low = float(stats.t.ppf(1.0 - target_quantile, tail_df))
        scale = _student_t_tail_scale(-float(q_vals[_IDX_Q01]), -float(q_vals[_IDX_Q50]), t_99)
        return float(q_vals[_IDX_Q01]) - scale * (t_low - t_99), "student_t_lower"
    nearest_idx = int(np.argmin(np.abs(_NATIVE_QUANTILES_ARR - target_quantile)))
    if abs(NATIVE_QUANTILES[nearest_idx] - target_quantile) <= 1e-12:
        return float(q_vals[nearest_idx]), "native"
    return float(np.interp(target_quantile, _NATIVE_QUANTILES_ARR, q_vals)), "interpolated"


__all__ = [
    "MAX_CONTEXT_STEPS",
    "NATIVE_QUANTILES",
    "Chronos2Backend",
    "Chronos2InferenceRequest",
    "TorchChronos2Backend",
    "build_calendar_covariates",
    "coerce_quantile_matrix",
    "extrapolate_quantile",
]
