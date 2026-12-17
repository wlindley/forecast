from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from toto2 import Toto2Model

NATIVE_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class TotoBackend(ABC):

    @abstractmethod
    def predict_quantiles(
        self,
        values: NDArray[np.float32],
        valid_mask: NDArray[np.bool_],
        *,
        horizon_steps: int,
        checkpoint_id: str,
        device: str,
        decode_block_size: int | None,
    ) -> NDArray[np.float64]: ...


def _to_numpy_float64(raw: Any) -> NDArray[np.float64]:
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    return np.asarray(raw, dtype=np.float64)


def _extract_quantile_matrix(raw_quantiles: Any, horizon_steps: int) -> NDArray[np.float64]:
    arr = _to_numpy_float64(raw_quantiles)
    if arr.ndim == 4:
        matrix = arr[:, 0, 0, :horizon_steps]
    elif arr.ndim == 3:
        matrix = arr[:, 0, :horizon_steps]
    elif arr.ndim == 2:
        matrix = arr[:, :horizon_steps]
    else:
        raise RuntimeError(f"Unexpected Toto quantile tensor rank {arr.ndim} with shape {arr.shape}")
    expected = (len(NATIVE_QUANTILES), horizon_steps)
    if matrix.shape != expected:
        raise RuntimeError(f"Unexpected Toto quantile output shape {matrix.shape}, expected {expected}")
    return np.asarray(matrix, dtype=np.float64)


def _resolve_patch_size(model: Any) -> int:
    patch_size = getattr(getattr(model, "config", None), "patch_size", None)
    if isinstance(patch_size, int) and not isinstance(patch_size, bool) and patch_size > 1:
        return patch_size
    return 1


def _pad_to_patch_multiple(
    values: NDArray[np.float32], valid_mask: NDArray[np.bool_], patch_size: int
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    rem = int(values.size) % patch_size
    if rem == 0:
        return values, valid_mask
    pad = patch_size - rem
    padded_values = np.concatenate((np.zeros(pad, dtype=np.float32), values))
    padded_mask = np.concatenate((np.zeros(pad, dtype=np.bool_), valid_mask))
    return padded_values, padded_mask


def _default_load_model(checkpoint_id: str, device: str) -> Any:
    return Toto2Model.from_pretrained(checkpoint_id).to(torch.device(device)).eval()


class TorchTotoBackend(TotoBackend):

    def __init__(self, *, load_model: Callable[[str, str], Any] = _default_load_model) -> None:
        if not callable(load_model):
            raise TypeError(f"load_model must be callable, got {type(load_model).__name__}")
        self._load_model_fn = load_model
        self._models: dict[tuple[str, str], Any] = {}

    def _get_model(self, checkpoint_id: str, device: str) -> Any:
        key = (checkpoint_id, device)
        model = self._models.get(key)
        if model is None:
            model = self._load_model_fn(checkpoint_id, device)
            self._models[key] = model
        return model

    def predict_quantiles(
        self,
        values: NDArray[np.float32],
        valid_mask: NDArray[np.bool_],
        *,
        horizon_steps: int,
        checkpoint_id: str,
        device: str,
        decode_block_size: int | None,
    ) -> NDArray[np.float64]:
        model = self._get_model(checkpoint_id, device)
        dev = torch.device(device)
        clean = np.where(valid_mask, values, np.float32(0.0)).astype(np.float32, copy=False)
        padded_values, padded_mask = _pad_to_patch_multiple(clean, valid_mask, _resolve_patch_size(model))
        target = torch.as_tensor(padded_values, dtype=torch.float32, device=dev).reshape(1, 1, -1)
        target_mask = torch.as_tensor(padded_mask, dtype=torch.bool, device=dev).reshape(1, 1, -1)
        series_ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
        kwargs: dict[str, Any] = {"horizon": horizon_steps, "has_missing_values": not bool(padded_mask.all())}
        if decode_block_size is not None:
            kwargs["decode_block_size"] = decode_block_size
        with torch.inference_mode():
            raw = model.forecast(
                {"target": target, "target_mask": target_mask, "series_ids": series_ids},
                **kwargs,
            )
        return _extract_quantile_matrix(raw, horizon_steps)
