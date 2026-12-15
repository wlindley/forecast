from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from chronos import Chronos3Pipeline
import numpy as np
from numpy.typing import NDArray
import torch

from forecast_common.validation import require_non_empty_str

DEFAULT_MODEL_ID = "amazon/chronos-3-tiny"
DEFAULT_DEVICE = "cpu"

CHRONOS3_NATIVE_QUANTILES: tuple[float, ...] = (
    0.001,
    0.005,
    *(round(i / 100.0, 2) for i in range(1, 100)),
    0.995,
    0.999,
)

_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}


class Chronos3Backend(ABC):

    @abstractmethod
    def predict_quantiles(
        self,
        target: NDArray[np.float64],
        past_covariates: Mapping[str, NDArray[np.float64]],
        future_covariates: Mapping[str, NDArray[np.float64]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> NDArray[np.float64]: ...

    def predict_quantiles_batch(
        self,
        items: Sequence[tuple[NDArray[np.float64], Mapping[str, NDArray[np.float64]], Mapping[str, NDArray[np.float64]]]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> list[NDArray[np.float64]]:
        return [
            self.predict_quantiles(t, pc, fc, prediction_length=prediction_length, quantile_levels=quantile_levels)
            for t, pc, fc in items
        ]


def normalize_quantile_output(raw: Any, prediction_length: int, n_quantiles: int) -> NDArray[np.float64]:
    quantiles = raw[0] if isinstance(raw, tuple) and len(raw) == 2 else raw
    item = quantiles[0] if isinstance(quantiles, (list, tuple)) else quantiles
    arr = np.asarray(
        item.detach().cpu().float().numpy() if hasattr(item, "detach") else item,
        dtype=np.float64,
    )
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        arr = arr[0, 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    expected = (prediction_length, n_quantiles)
    if arr.shape != expected:
        raise ValueError(f"Chronos-3 output shape {arr.shape} != expected {expected}")
    return arr


def normalize_quantile_batch(
    raw: Any, batch_size: int, prediction_length: int, n_quantiles: int
) -> list[NDArray[np.float64]]:
    if batch_size == 1:
        return [normalize_quantile_output(raw, prediction_length, n_quantiles)]
    quantiles = raw[0] if isinstance(raw, tuple) and len(raw) == 2 else raw
    if isinstance(quantiles, (list, tuple)):
        if len(quantiles) != batch_size:
            raise ValueError(f"Chronos-3 batch output length {len(quantiles)} != expected {batch_size}")
        return [normalize_quantile_output(item, prediction_length, n_quantiles) for item in quantiles]
    arr = np.asarray(
        quantiles.detach().cpu().float().numpy() if hasattr(quantiles, "detach") else quantiles,
        dtype=np.float64,
    )
    if arr.ndim not in (3, 4) or arr.shape[0] != batch_size:
        raise ValueError(f"Chronos-3 batch output shape {arr.shape} incompatible with batch_size={batch_size}")
    return [normalize_quantile_output(arr[i], prediction_length, n_quantiles) for i in range(batch_size)]


def _build_entry(
    target: NDArray[np.float64],
    past_covariates: Mapping[str, NDArray[np.float64]],
    future_covariates: Mapping[str, NDArray[np.float64]],
) -> dict[str, object]:
    entry: dict[str, object] = {"target": np.asarray(target, dtype=np.float32)}
    if past_covariates:
        entry["past_covariates"] = {k: np.asarray(v, dtype=np.float32) for k, v in past_covariates.items()}
    if future_covariates:
        entry["future_covariates"] = {k: np.asarray(v, dtype=np.float32) for k, v in future_covariates.items()}
    return entry


def _default_load_pipeline(model_id: str, device: str) -> Any:
    key = (model_id, device)
    pipeline = _PIPELINE_CACHE.get(key)
    if pipeline is None:
        pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device)
        _PIPELINE_CACHE[key] = pipeline
    return pipeline


class TorchChronos3Backend(Chronos3Backend):

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = DEFAULT_DEVICE,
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

    def predict_quantiles(
        self,
        target: NDArray[np.float64],
        past_covariates: Mapping[str, NDArray[np.float64]],
        future_covariates: Mapping[str, NDArray[np.float64]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> NDArray[np.float64]:
        return self.predict_quantiles_batch(
            ((target, past_covariates, future_covariates),),
            prediction_length=prediction_length,
            quantile_levels=quantile_levels,
        )[0]

    def predict_quantiles_batch(
        self,
        items: Sequence[tuple[NDArray[np.float64], Mapping[str, NDArray[np.float64]], Mapping[str, NDArray[np.float64]]]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> list[NDArray[np.float64]]:
        if not items:
            return []
        pipeline = self._get_pipeline()
        entries = [_build_entry(t, pc, fc) for t, pc, fc in items]
        with torch.inference_mode():
            raw = pipeline.predict_quantiles(
                inputs=entries,
                prediction_length=prediction_length,
                quantile_levels=list(quantile_levels),
            )
        return normalize_quantile_batch(raw, len(items), prediction_length, len(quantile_levels))
