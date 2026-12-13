from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
import importlib
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from forecast_common.validation import require_non_empty_str

MAX_CONTEXT_STEPS = 8192
NATIVE_QUANTILES: tuple[float, ...] = (
    0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
)
_NATIVE_QUANTILES_ARR = np.asarray(NATIVE_QUANTILES, dtype=np.float64)
_IDX_Q01 = 0
_IDX_Q05 = 1
_IDX_Q50 = 10
_IDX_Q95 = 19
_IDX_Q99 = 20
_SECONDS_PER_DAY = 86_400
_INSTALL_HINT = "python3 -m pip install torch chronos-forecasting"


@dataclass(frozen=True)
class Chronos2InferenceRequest:

    target: NDArray[np.float32]
    past_covariates: Mapping[str, NDArray[np.float32]]
    future_covariates: Mapping[str, NDArray[np.float32]]
    prediction_length: int
    quantile_levels: tuple[float, ...]


class Chronos2Backend(ABC):

    @abstractmethod
    def predict_quantiles(self, request: Chronos2InferenceRequest) -> NDArray[np.float64]: ...


def _to_numpy_array(value: Any) -> NDArray[np.float64]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def coerce_quantile_matrix(raw: Any, prediction_length: int, n_quantiles: int) -> NDArray[np.float64]:
    item = raw[0] if isinstance(raw, (list, tuple)) else raw
    arr = _to_numpy_array(item)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        arr = arr[0, 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    expected = (prediction_length, n_quantiles)
    if arr.shape != expected:
        raise ValueError(f"Chronos-2 backend returned shape {arr.shape}, expected {expected}")
    if not np.isfinite(arr).all():
        raise ValueError("Chronos-2 backend returned non-finite quantile predictions")
    return arr


class LazyChronos2Backend(Chronos2Backend):

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        *,
        import_module: Callable[[str], Any] = importlib.import_module,
    ) -> None:
        self._model_id = require_non_empty_str(model_id, "model_id", trimmed=True)
        self._device = require_non_empty_str(device, "device", trimmed=True)
        self._import_module = import_module
        self._torch: Any = None
        self._pipeline: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def device(self) -> str:
        return self._device

    def _load_runtime(self) -> tuple[Any, Any]:
        if self._pipeline is not None:
            return self._torch, self._pipeline
        try:
            torch_mod = self._import_module("torch")
            chronos_mod = self._import_module("chronos")
            pipeline_cls = getattr(chronos_mod, "Chronos2Pipeline")
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"Chronos2Forecaster requires optional dependencies 'torch' and 'chronos-forecasting' "
                f"(install with: {_INSTALL_HINT}): {exc}"
            ) from exc
        pipeline = pipeline_cls.from_pretrained(self._model_id, device_map=self._device)
        self._torch = torch_mod
        self._pipeline = pipeline
        return torch_mod, pipeline

    def predict_quantiles(self, request: Chronos2InferenceRequest) -> NDArray[np.float64]:
        torch_mod, pipeline = self._load_runtime()
        item: dict[str, Any] = {"target": request.target}
        if request.past_covariates:
            item["past_covariates"] = dict(request.past_covariates)
        if request.future_covariates:
            item["future_covariates"] = dict(request.future_covariates)
        with torch_mod.inference_mode():
            result = pipeline.predict_quantiles(
                [item],
                prediction_length=request.prediction_length,
                quantile_levels=list(request.quantile_levels),
            )
        raw_quantiles = result[0] if isinstance(result, tuple) else result
        return coerce_quantile_matrix(raw_quantiles, request.prediction_length, len(request.quantile_levels))


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def _local_seconds(ts_utc: NDArray[np.int64], tz: ZoneInfo) -> NDArray[np.int64]:
    if ts_utc.size == 0:
        return np.empty(0, dtype=np.int64)
    utc_days = ts_utc // _SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    bound_offs = [_utc_offset_seconds(d * _SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array([_utc_offset_seconds(int(t), tz) for t in ts_utc[mask]], dtype=np.int64)
    return ts_utc + offsets


def build_calendar_covariates(ts_utc: NDArray[np.int64], tz: ZoneInfo) -> dict[str, NDArray[np.float32]]:
    local_sec = _local_seconds(ts_utc, tz)
    tod_frac = (local_sec % _SECONDS_PER_DAY).astype(np.float64) / float(_SECONDS_PER_DAY)
    local_day = local_sec // _SECONDS_PER_DAY
    dow = (local_day + 3) % 7
    dow_frac = (dow.astype(np.float64) + tod_frac) / 7.0
    two_pi = 2.0 * np.pi
    return {
        "sin_tod": np.sin(two_pi * tod_frac).astype(np.float32),
        "cos_tod": np.cos(two_pi * tod_frac).astype(np.float32),
        "sin_dow": np.sin(two_pi * dow_frac).astype(np.float32),
        "cos_dow": np.cos(two_pi * dow_frac).astype(np.float32),
        "is_weekend": (dow >= 5).astype(np.float32),
    }


def _student_t_tail_scale(q_anchor: float, q_mid: float, q_inner: float, t_anchor: float, t_inner: float) -> float:
    return max((q_anchor - q_mid) / t_anchor, (q_anchor - q_inner) / (t_anchor - t_inner), 0.0)


def extrapolate_quantile(
    native_values: NDArray[np.float64], target_quantile: float, tail_df: float
) -> tuple[float, str]:
    if native_values.shape != (len(NATIVE_QUANTILES),) or not np.isfinite(native_values).all():
        raise ValueError(f"Expected {len(NATIVE_QUANTILES)} finite native quantile values")
    q_vals = np.maximum.accumulate(native_values)
    t_99 = float(stats.t.ppf(0.99, tail_df))
    t_95 = float(stats.t.ppf(0.95, tail_df))
    if target_quantile > NATIVE_QUANTILES[-1]:
        t_q = float(stats.t.ppf(target_quantile, tail_df))
        scale = _student_t_tail_scale(
            float(q_vals[_IDX_Q99]), float(q_vals[_IDX_Q50]), float(q_vals[_IDX_Q95]), t_99, t_95
        )
        return float(q_vals[_IDX_Q99]) + scale * (t_q - t_99), "student_t_upper"
    if target_quantile < NATIVE_QUANTILES[0]:
        t_low = float(stats.t.ppf(1.0 - target_quantile, tail_df))
        scale = _student_t_tail_scale(
            -float(q_vals[_IDX_Q01]), -float(q_vals[_IDX_Q50]), -float(q_vals[_IDX_Q05]), t_99, t_95
        )
        return float(q_vals[_IDX_Q01]) - scale * (t_low - t_99), "student_t_lower"
    nearest_idx = int(np.argmin(np.abs(_NATIVE_QUANTILES_ARR - target_quantile)))
    if abs(NATIVE_QUANTILES[nearest_idx] - target_quantile) <= 1e-12:
        return float(q_vals[nearest_idx]), "native"
    return float(np.interp(target_quantile, _NATIVE_QUANTILES_ARR, q_vals)), "interpolated"
