from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import importlib
import importlib.util
from typing import Any

import numpy as np
from numpy.typing import NDArray

NATIVE_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
_INSTALL_HINT = (
    "TotoForecaster requires optional dependencies 'torch' and 'toto-models' (module 'toto2'); "
    "install them with `python3 -m pip install torch toto-models`"
)


def is_toto_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("toto2") is not None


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


def _import_toto_modules(import_fn: Callable[[str], Any]) -> tuple[Any, Any]:
    try:
        torch_mod = import_fn("torch")
        toto2_mod = import_fn("toto2")
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    if not hasattr(toto2_mod, "Toto2Model"):
        raise ImportError(f"{_INSTALL_HINT} (missing Toto2Model in toto2)")
    return torch_mod, toto2_mod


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


class LazyTotoBackend(TotoBackend):

    def __init__(self, *, import_fn: Callable[[str], Any] = importlib.import_module) -> None:
        if not callable(import_fn):
            raise TypeError(f"import_fn must be callable, got {type(import_fn).__name__}")
        self._import_fn = import_fn
        self._models: dict[tuple[str, str], Any] = {}

    def _load_model(self, torch_mod: Any, toto2_mod: Any, checkpoint_id: str, device: str) -> Any:
        key = (checkpoint_id, device)
        model = self._models.get(key)
        if model is None:
            dev = torch_mod.device(device)
            loaded = toto2_mod.Toto2Model.from_pretrained(checkpoint_id)
            model = loaded.to(dev).eval()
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
        torch_mod, toto2_mod = _import_toto_modules(self._import_fn)
        model = self._load_model(torch_mod, toto2_mod, checkpoint_id, device)
        dev = torch_mod.device(device)
        clean = np.where(valid_mask, values, np.float32(0.0)).astype(np.float32, copy=False)
        target = torch_mod.as_tensor(clean, dtype=torch_mod.float32, device=dev).reshape(1, 1, -1)
        target_mask = torch_mod.as_tensor(valid_mask, dtype=torch_mod.bool, device=dev).reshape(1, 1, -1)
        series_ids = torch_mod.zeros((1, 1), dtype=torch_mod.long, device=dev)
        kwargs: dict[str, Any] = {"horizon": horizon_steps, "has_missing_values": not bool(valid_mask.all())}
        if decode_block_size is not None:
            kwargs["decode_block_size"] = decode_block_size
        with torch_mod.inference_mode():
            raw = model.forecast(
                {"target": target, "target_mask": target_mask, "series_ids": series_ids},
                **kwargs,
            )
        return _extract_quantile_matrix(raw, horizon_steps)
