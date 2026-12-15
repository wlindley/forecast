from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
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

    def predict_quantiles_batch(
        self,
        items: Sequence[tuple[NDArray[np.float32], NDArray[np.bool_]]],
        *,
        horizon_steps: int,
        checkpoint_id: str,
        device: str,
        decode_block_size: int | None,
    ) -> list[NDArray[np.float64]]:
        return [
            self.predict_quantiles(
                v, m, horizon_steps=horizon_steps, checkpoint_id=checkpoint_id,
                device=device, decode_block_size=decode_block_size,
            )
            for v, m in items
        ]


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


def _extract_quantile_batch(raw_quantiles: Any, batch_size: int, horizon_steps: int) -> list[NDArray[np.float64]]:
    arr = _to_numpy_float64(raw_quantiles)
    if batch_size == 1:
        return [_extract_quantile_matrix(arr, horizon_steps)]
    expected = (len(NATIVE_QUANTILES), horizon_steps)
    if arr.ndim == 4 and arr.shape[1] == batch_size:
        mats = [np.asarray(arr[:, i, 0, :horizon_steps], dtype=np.float64) for i in range(batch_size)]
    elif arr.ndim == 3 and arr.shape[1] == batch_size:
        mats = [np.asarray(arr[:, i, :horizon_steps], dtype=np.float64) for i in range(batch_size)]
    else:
        raise RuntimeError(f"Unexpected Toto batch quantile shape {arr.shape} for batch_size={batch_size}")
    if any(m.shape != expected for m in mats):
        raise RuntimeError(f"Unexpected Toto batch quantile slice shape {[m.shape for m in mats]}, expected {expected}")
    return mats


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
        return self.predict_quantiles_batch(
            ((values, valid_mask),), horizon_steps=horizon_steps, checkpoint_id=checkpoint_id,
            device=device, decode_block_size=decode_block_size,
        )[0]

    def _run_equal_len_batch(
        self,
        model: Any,
        items: Sequence[tuple[NDArray[np.float32], NDArray[np.bool_]]],
        *,
        horizon_steps: int,
        device: str,
        decode_block_size: int | None,
    ) -> list[NDArray[np.float64]]:
        dev = torch.device(device)
        bsz = len(items)
        clean = np.stack([np.where(m, v, np.float32(0.0)).astype(np.float32, copy=False) for v, m in items], axis=0)
        mask_arr = np.stack([m for _, m in items], axis=0)
        target = torch.as_tensor(clean, dtype=torch.float32, device=dev).unsqueeze(1)
        target_mask = torch.as_tensor(mask_arr, dtype=torch.bool, device=dev).unsqueeze(1)
        series_ids = torch.zeros((bsz, 1), dtype=torch.long, device=dev)
        kwargs: dict[str, Any] = {"horizon": horizon_steps, "has_missing_values": not bool(mask_arr.all())}
        if decode_block_size is not None:
            kwargs["decode_block_size"] = decode_block_size
        with torch.inference_mode():
            raw = model.forecast({"target": target, "target_mask": target_mask, "series_ids": series_ids}, **kwargs)
        return _extract_quantile_batch(raw, bsz, horizon_steps)

    def predict_quantiles_batch(
        self,
        items: Sequence[tuple[NDArray[np.float32], NDArray[np.bool_]]],
        *,
        horizon_steps: int,
        checkpoint_id: str,
        device: str,
        decode_block_size: int | None,
    ) -> list[NDArray[np.float64]]:
        if not items:
            return []
        model = self._get_model(checkpoint_id, device)
        results: list[NDArray[np.float64] | None] = [None] * len(items)
        by_len: dict[int, list[int]] = {}
        for idx, (values, _) in enumerate(items):
            by_len.setdefault(int(values.size), []).append(idx)
        for indices in by_len.values():
            sub_items = [items[i] for i in indices]
            mats = self._run_equal_len_batch(
                model, sub_items, horizon_steps=horizon_steps, device=device, decode_block_size=decode_block_size
            )
            for idx, mat in zip(indices, mats):
                results[idx] = mat
        return [m for m in results if m is not None]
