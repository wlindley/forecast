from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
import importlib
import importlib.util
from typing import Any

import numpy as np
from numpy.typing import NDArray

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

_OPTIONAL_INSTALL_HINT = (
    "Chronos3Forecaster requires optional dependencies 'torch' and 'chronos-forecasting>=3.0'. "
    'Install with: pip install torch "chronos-forecasting>=3.0"'
)
_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}


def is_chronos3_available() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("chronos") is not None
    )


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


def _import_chronos3_runtime() -> tuple[Any, Any]:
    try:
        torch_mod = importlib.import_module("torch")
        chronos_mod = importlib.import_module("chronos")
    except ImportError as exc:
        raise ImportError(_OPTIONAL_INSTALL_HINT) from exc
    pipeline_cls = getattr(chronos_mod, "Chronos3Pipeline", None)
    if pipeline_cls is None:
        raise ImportError(
            "Installed 'chronos' package lacks Chronos3Pipeline. "
            'Upgrade with: pip install "chronos-forecasting>=3.0"'
        )
    return torch_mod, pipeline_cls


class TorchChronos3Backend(Chronos3Backend):

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = DEFAULT_DEVICE) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    def _load_runtime(self) -> tuple[Any, Any]:
        torch_mod, pipeline_cls = _import_chronos3_runtime()
        key = (self._model_id, self._device)
        pipeline = _PIPELINE_CACHE.get(key)
        if pipeline is None:
            pipeline = pipeline_cls.from_pretrained(self._model_id, device_map=self._device)
            _PIPELINE_CACHE[key] = pipeline
        return torch_mod, pipeline

    def predict_quantiles(
        self,
        target: NDArray[np.float64],
        past_covariates: Mapping[str, NDArray[np.float64]],
        future_covariates: Mapping[str, NDArray[np.float64]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> NDArray[np.float64]:
        torch_mod, pipeline = self._load_runtime()
        entry: dict[str, object] = {"target": np.asarray(target, dtype=np.float32)}
        if past_covariates:
            entry["past_covariates"] = {k: np.asarray(v, dtype=np.float32) for k, v in past_covariates.items()}
        if future_covariates:
            entry["future_covariates"] = {k: np.asarray(v, dtype=np.float32) for k, v in future_covariates.items()}
        with torch_mod.inference_mode():
            raw = pipeline.predict_quantiles(
                inputs=[entry],
                prediction_length=prediction_length,
                quantile_levels=list(quantile_levels),
            )
        return normalize_quantile_output(raw, prediction_length, len(quantile_levels))
