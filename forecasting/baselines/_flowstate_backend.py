from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from tsfm_public.models.flowstate import FlowStateForPrediction

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int

FLOWSTATE_DEFAULT_MODEL_ID = "ibm-granite/granite-timeseries-flowstate-r1"
FLOWSTATE_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_MODEL_CACHE: dict[tuple[str, str | None, str], Any] = {}


class FlowStateBackend(ABC):

    @abstractmethod
    def predict_quantiles(
        self,
        values: NDArray[np.float64],
        *,
        horizon_steps: int,
        scale_factor: float,
    ) -> tuple[tuple[float, ...], NDArray[np.float64]] | None: ...

    def predict_quantiles_batch(
        self,
        values_batch: Sequence[NDArray[np.float64]],
        *,
        horizon_steps: int,
        scale_factor: float,
    ) -> list[tuple[tuple[float, ...], NDArray[np.float64]] | None]:
        return [
            self.predict_quantiles(v, horizon_steps=horizon_steps, scale_factor=scale_factor)
            for v in values_batch
        ]


def _to_numpy_array(tensor_like: Any) -> NDArray[np.float64]:
    obj = tensor_like
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "numpy"):
        obj = obj.numpy()
    return np.asarray(obj, dtype=np.float64)


def _resolve_quantile_levels(count: int, config_quantiles: object) -> tuple[float, ...]:
    if isinstance(config_quantiles, Sequence) and not isinstance(config_quantiles, (str, bytes)):
        if len(config_quantiles) == count:
            levels = tuple(float(q) for q in config_quantiles)
            if all(0.0 < q < 1.0 for q in levels) and all(a < b for a, b in zip(levels, levels[1:])):
                return levels
    if count == len(FLOWSTATE_QUANTILES):
        return FLOWSTATE_QUANTILES
    raise ValueError(f"Unsupported FlowState quantile dimension: {count}")


def extract_flowstate_quantiles_batch(
    raw_output: Any,
    *,
    batch_size: int,
    horizon_steps: int,
    config_quantiles: object = None,
) -> list[tuple[tuple[float, ...], NDArray[np.float64]] | None]:
    require_pos_int(horizon_steps, "horizon_steps")
    payload = getattr(raw_output, "prediction_outputs", raw_output)
    arr = _to_numpy_array(payload)
    if arr.ndim != 4 or arr.shape[0] < batch_size or arr.shape[3] < 1:
        raise ValueError(f"Unexpected FlowState prediction_outputs shape: {arr.shape!r}")
    if arr.shape[2] < horizon_steps:
        return [None] * batch_size
    levels = _resolve_quantile_levels(int(arr.shape[1]), config_quantiles)
    results: list[tuple[tuple[float, ...], NDArray[np.float64]] | None] = []
    for i in range(batch_size):
        q_values = np.ascontiguousarray(arr[i, :, horizon_steps - 1, 0], dtype=np.float64)
        results.append((levels, q_values) if np.all(np.isfinite(q_values)) else None)
    return results


def extract_flowstate_quantiles(
    raw_output: Any,
    *,
    horizon_steps: int,
    config_quantiles: object = None,
) -> tuple[tuple[float, ...], NDArray[np.float64]] | None:
    return extract_flowstate_quantiles_batch(
        raw_output, batch_size=1, horizon_steps=horizon_steps, config_quantiles=config_quantiles
    )[0]


def _validate_backend_inputs(values: NDArray[np.float64], horizon_steps: int, scale_factor: float) -> None:
    require_pos_int(horizon_steps, "horizon_steps")
    sf = require_finite_float(scale_factor, "scale_factor")
    if sf <= 0.0:
        raise ValueError(f"scale_factor must be > 0, got {sf!r}")
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a non-empty 1D finite float64 array")


def _default_load_predictor(model_id: str, revision: str | None, device: str) -> Any:
    key = (model_id, revision, device)
    predictor = _MODEL_CACHE.get(key)
    if predictor is None:
        kwargs: dict[str, object] = {} if revision is None else {"revision": revision}
        predictor = FlowStateForPrediction.from_pretrained(model_id, **kwargs).to(device)
        predictor.eval()
        _MODEL_CACHE[key] = predictor
    return predictor


class GraniteFlowStateBackend(FlowStateBackend):

    def __init__(
        self,
        model_id: str = FLOWSTATE_DEFAULT_MODEL_ID,
        *,
        revision: str | None = None,
        device: str = "cpu",
        load_predictor: Callable[[str, str | None, str], Any] = _default_load_predictor,
    ) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._revision = None if revision is None else require_non_empty_str(revision, "revision", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)
        self._load_predictor = load_predictor
        self._predictor: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def device(self) -> str:
        return self._device

    def _get_predictor(self) -> Any:
        if self._predictor is None:
            self._predictor = self._load_predictor(self._model_id, self._revision, self._device)
        return self._predictor

    def predict_quantiles(
        self,
        values: NDArray[np.float64],
        *,
        horizon_steps: int,
        scale_factor: float,
    ) -> tuple[tuple[float, ...], NDArray[np.float64]] | None:
        return self.predict_quantiles_batch((values,), horizon_steps=horizon_steps, scale_factor=scale_factor)[0]

    def predict_quantiles_batch(
        self,
        values_batch: Sequence[NDArray[np.float64]],
        *,
        horizon_steps: int,
        scale_factor: float,
    ) -> list[tuple[tuple[float, ...], NDArray[np.float64]] | None]:
        if not values_batch:
            return []
        for values in values_batch:
            _validate_backend_inputs(values, horizon_steps, scale_factor)
        predictor = self._get_predictor()
        cfg_q = getattr(getattr(predictor, "config", None), "quantiles", None)
        results: list[tuple[tuple[float, ...], NDArray[np.float64]] | None] = [None] * len(values_batch)
        by_len: dict[int, list[int]] = {}
        for idx, values in enumerate(values_batch):
            by_len.setdefault(int(values.size), []).append(idx)
        for indices in by_len.values():
            stacked = np.stack([values_batch[i] for i in indices], axis=1).astype(np.float32, copy=False)
            tensor = torch.as_tensor(stacked, dtype=torch.float32, device=self._device).unsqueeze(-1)
            with torch.inference_mode():
                output = predictor(
                    tensor, scale_factor=float(scale_factor), prediction_length=int(horizon_steps), batch_first=False
                )
            batch_out = extract_flowstate_quantiles_batch(
                output, batch_size=len(indices), horizon_steps=horizon_steps, config_quantiles=cfg_q
            )
            for idx, item in zip(indices, batch_out):
                results[idx] = item
        return results
