from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_MOIRAI_MODEL_ID = "Salesforce/moirai-2.0-R-small"
MOIRAI_OPTIONAL_DEPENDENCIES: tuple[str, ...] = ("torch", "uni2ts")
DEFAULT_MOIRAI_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

MoiraiRuntimeLoader = Callable[[str], tuple[Any, Any, Any]]


class MoiraiBackend(ABC):

    @abstractmethod
    def predict_quantiles(
        self,
        series: NDArray[np.float64],
        horizon_steps: int,
        *,
        model_id: str,
        context_length: int,
    ) -> tuple[tuple[float, ...], NDArray[np.float64]]: ...


def _load_uni2ts_runtime(model_id: str) -> tuple[Any, Any, Any]:
    try:
        torch_mod = importlib.import_module("torch")
        moirai2_mod = importlib.import_module("uni2ts.model.moirai2")
    except ImportError as exc:
        raise ImportError(
            "MoiraiForecaster requires optional dependencies 'torch' and 'uni2ts'. "
            "Install with: python3 -m pip install torch uni2ts"
        ) from exc
    module_cls = getattr(moirai2_mod, "Moirai2Module")
    forecast_cls = getattr(moirai2_mod, "Moirai2Forecast")
    module = module_cls.from_pretrained(model_id)
    if hasattr(module, "to"):
        module = module.to("cpu")
    if hasattr(module, "eval"):
        module.eval()
    return torch_mod, forecast_cls, module


def _resolve_quantile_levels(module: Any) -> tuple[float, ...]:
    raw = getattr(module, "quantile_levels", None)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) > 0:
        levels = tuple(float(q) for q in raw)
        if all(0.0 < q < 1.0 for q in levels):
            return levels
    return DEFAULT_MOIRAI_QUANTILES


def _to_float64_array(raw: Any) -> NDArray[np.float64]:
    val = raw
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=np.float64)


def _extract_horizon_quantiles(
    arr: NDArray[np.float64],
    num_quantiles: int,
    horizon_steps: int,
) -> NDArray[np.float64]:
    squeezed = arr[0] if arr.ndim == 3 and arr.shape[0] == 1 else arr
    if squeezed.ndim != 2:
        raise ValueError(
            f"Expected 2D or (1, Q, H) Moirai output, got shape {arr.shape!r}"
        )
    if squeezed.shape == (num_quantiles, horizon_steps):
        return np.asarray(squeezed[:, horizon_steps - 1], dtype=np.float64)
    if squeezed.shape == (horizon_steps, num_quantiles):
        return np.asarray(squeezed[horizon_steps - 1, :], dtype=np.float64)
    raise ValueError(
        f"Unexpected Moirai output shape {squeezed.shape!r} for "
        f"num_quantiles={num_quantiles}, horizon_steps={horizon_steps}"
    )


class Uni2tsMoiraiBackend(MoiraiBackend):

    def __init__(self, *, runtime_loader: MoiraiRuntimeLoader | None = None) -> None:
        self._runtime_loader: MoiraiRuntimeLoader = (
            _load_uni2ts_runtime if runtime_loader is None else runtime_loader
        )
        self._runtime_cache: dict[str, tuple[Any, Any, Any]] = {}

    def _get_runtime(self, model_id: str) -> tuple[Any, Any, Any]:
        cached = self._runtime_cache.get(model_id)
        if cached is None:
            cached = self._runtime_loader(model_id)
            self._runtime_cache[model_id] = cached
        return cached

    def predict_quantiles(
        self,
        series: NDArray[np.float64],
        horizon_steps: int,
        *,
        model_id: str,
        context_length: int,
    ) -> tuple[tuple[float, ...], NDArray[np.float64]]:
        torch_mod, forecast_cls, module = self._get_runtime(model_id)
        model = forecast_cls(
            module=module,
            prediction_length=horizon_steps,
            context_length=context_length,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
        if hasattr(model, "eval"):
            model.eval()
        past = np.asarray(series, dtype=np.float32)
        with torch_mod.no_grad():
            raw_out = model.predict([past])
        levels = _resolve_quantile_levels(module)
        arr = _to_float64_array(raw_out)
        return levels, _extract_horizon_quantiles(arr, len(levels), horizon_steps)
