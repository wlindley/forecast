from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import importlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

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


def _import_flowstate_runtime(import_module: Callable[[str], Any]) -> tuple[Any, Any]:
    missing: list[str] = []
    torch_mod: Any = None
    flowstate_cls: Any = None
    try:
        torch_mod = import_module("torch")
    except ImportError:
        missing.append("torch")
    try:
        tsfm_mod = import_module("tsfm_public")
        flowstate_cls = getattr(tsfm_mod, "FlowStateForPrediction", None)
        if flowstate_cls is None:
            flowstate_mod = import_module("tsfm_public.models.flowstate")
            flowstate_cls = getattr(flowstate_mod, "FlowStateForPrediction")
    except (ImportError, AttributeError):
        missing.append("granite-tsfm")
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            f"FlowStateForecaster requires dependencies ({joined}); "
            "install them with: python3 -m pip install -r requirements.txt"
        )
    return torch_mod, flowstate_cls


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


def extract_flowstate_quantiles(
    raw_output: Any,
    *,
    horizon_steps: int,
    config_quantiles: object = None,
) -> tuple[tuple[float, ...], NDArray[np.float64]] | None:
    require_pos_int(horizon_steps, "horizon_steps")
    payload = getattr(raw_output, "prediction_outputs", raw_output)
    arr = _to_numpy_array(payload)
    if arr.ndim != 4 or arr.shape[0] < 1 or arr.shape[3] < 1:
        raise ValueError(f"Unexpected FlowState prediction_outputs shape: {arr.shape!r}")
    if arr.shape[2] < horizon_steps:
        return None
    q_values = np.ascontiguousarray(arr[0, :, horizon_steps - 1, 0], dtype=np.float64)
    if not np.all(np.isfinite(q_values)):
        return None
    levels = _resolve_quantile_levels(int(q_values.shape[0]), config_quantiles)
    return levels, q_values


def _validate_backend_inputs(values: NDArray[np.float64], horizon_steps: int, scale_factor: float) -> None:
    require_pos_int(horizon_steps, "horizon_steps")
    sf = require_finite_float(scale_factor, "scale_factor")
    if sf <= 0.0:
        raise ValueError(f"scale_factor must be > 0, got {sf!r}")
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a non-empty 1D finite float64 array")


class GraniteFlowStateBackend(FlowStateBackend):

    def __init__(
        self,
        model_id: str = FLOWSTATE_DEFAULT_MODEL_ID,
        *,
        revision: str | None = None,
        device: str = "cpu",
        import_module: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._revision = None if revision is None else require_non_empty_str(revision, "revision", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)
        self._import_module = import_module

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str | None:
        return self._revision

    @property
    def device(self) -> str:
        return self._device

    def _ensure_loaded(self) -> tuple[Any, Any]:
        torch_mod, flowstate_cls = _import_flowstate_runtime(self._import_module)
        key = (self._model_id, self._revision, self._device)
        predictor = _MODEL_CACHE.get(key)
        if predictor is None:
            kwargs: dict[str, object] = {}
            if self._revision is not None:
                kwargs["revision"] = self._revision
            predictor = flowstate_cls.from_pretrained(self._model_id, **kwargs)
            predictor = predictor.to(self._device)
            predictor.eval()
            _MODEL_CACHE[key] = predictor
        return torch_mod, predictor

    def predict_quantiles(
        self,
        values: NDArray[np.float64],
        *,
        horizon_steps: int,
        scale_factor: float,
    ) -> tuple[tuple[float, ...], NDArray[np.float64]] | None:
        _validate_backend_inputs(values, horizon_steps, scale_factor)
        torch_mod, predictor = self._ensure_loaded()
        tensor = torch_mod.tensor(values, dtype=torch_mod.float32, device=self._device).reshape(-1, 1, 1)
        with torch_mod.inference_mode():
            output = predictor(
                tensor,
                scale_factor=float(scale_factor),
                prediction_length=int(horizon_steps),
                batch_first=False,
            )
        cfg_q = getattr(getattr(predictor, "config", None), "quantiles", None)
        return extract_flowstate_quantiles(output, horizon_steps=horizon_steps, config_quantiles=cfg_q)
