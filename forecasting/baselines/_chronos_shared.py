from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import validate_can_predict_args
from forecasting.models import (
    ForecastContext,
    ForecastRequest,
    effective_normalize_by_active_entities,
    require_aligned_span,
)

_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class ChronosInferenceRequest:

    target: NDArray[np.float32]
    past_covariates: Mapping[str, NDArray[np.float32]]
    future_covariates: Mapping[str, NDArray[np.float32]]
    prediction_length: int
    quantile_levels: tuple[float, ...]


class ChronosBackend(ABC):

    @abstractmethod
    def predict_quantiles(self, request: ChronosInferenceRequest) -> NDArray[np.float64]: ...

    def predict_quantiles_batch(
        self, requests: Sequence[ChronosInferenceRequest]
    ) -> list[NDArray[np.float64]]:
        return [self.predict_quantiles(req) for req in requests]


@dataclass(frozen=True, slots=True)
class PreparedChronosContext:
    target: NDArray[np.float32]
    past_ts: NDArray[np.int64]
    valid_count: int
    scale: float
    staleness_seconds: int


def _to_numpy_array(value: Any) -> NDArray[np.float64]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def coerce_quantile_matrix(
    raw: Any, prediction_length: int, n_quantiles: int, *, label: str = "Chronos"
) -> NDArray[np.float64]:
    item = raw[0] if isinstance(raw, (list, tuple)) else raw
    arr = _to_numpy_array(item)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        arr = arr[0, 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    expected = (prediction_length, n_quantiles)
    if arr.shape != expected:
        raise ValueError(f"{label} backend returned shape {arr.shape}, expected {expected}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} backend returned non-finite quantile predictions")
    return arr


def build_pipeline_item(request: ChronosInferenceRequest) -> dict[str, Any]:
    item: dict[str, Any] = {"target": request.target}
    if request.past_covariates:
        item["past_covariates"] = dict(request.past_covariates)
    if request.future_covariates:
        item["future_covariates"] = dict(request.future_covariates)
    return item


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


def _normalize_values(
    valid: list[tuple[int, float, int]], latest_entities: int, normalize: bool
) -> tuple[NDArray[np.float64], float]:
    vals = np.fromiter((row[1] for row in valid), dtype=np.float64, count=len(valid))
    if not normalize:
        return vals, 1.0
    entities = np.fromiter((row[2] for row in valid), dtype=np.float64, count=len(valid))
    return vals / entities, float(latest_entities)


def _build_target_grid(
    valid: list[tuple[int, float, int]], origin_utc: int, latest_entities: int, use_norm: bool
) -> tuple[NDArray[np.float32], NDArray[np.int64], float]:
    grid_start = valid[0][0]
    n_steps = (origin_utc - grid_start) // INTERVAL_SECONDS + 1
    ts_arr = np.fromiter((row[0] for row in valid), dtype=np.int64, count=len(valid))
    vals, scale = _normalize_values(valid, latest_entities, use_norm)
    target = np.full(n_steps, np.nan, dtype=np.float32)
    target[(ts_arr - grid_start) // INTERVAL_SECONDS] = vals.astype(np.float32)
    past_ts = grid_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
    return target, past_ts, scale


def prepare_chronos_context(
    context: ForecastContext,
    request: ForecastRequest,
    *,
    lookback_seconds: int,
    max_context_steps: int,
    max_staleness_seconds: int,
    min_valid_points: int,
    normalize_by_active_entities: bool,
) -> PreparedChronosContext | None:
    latest = context.target.latest_valid
    if latest is None or latest.load_kw is None:
        return None
    staleness = request.origin_utc - latest.timestamp_utc
    if staleness > max_staleness_seconds:
        return None
    max_steps = min(lookback_seconds // INTERVAL_SECONDS, max_context_steps)
    window_start = request.origin_utc - (max_steps - 1) * INTERVAL_SECONDS
    valid = [
        (pt.timestamp_utc, pt.load_kw, pt.active_entities)
        for pt in context.target.points
        if pt.load_kw is not None and window_start <= pt.timestamp_utc <= context.as_of_utc
    ]
    if len(valid) < min_valid_points:
        return None
    use_norm = effective_normalize_by_active_entities(normalize_by_active_entities, context)
    target, past_ts, scale = _build_target_grid(valid, request.origin_utc, latest.active_entities, use_norm)
    return PreparedChronosContext(target, past_ts, len(valid), scale, staleness)


def build_inference_request(
    prepared: PreparedChronosContext,
    context: ForecastContext,
    request: ForecastRequest,
    *,
    use_calendar_covariates: bool,
    quantile_levels: tuple[float, ...],
) -> ChronosInferenceRequest:
    horizon_steps = request.horizon_steps
    if use_calendar_covariates:
        tz = ZoneInfo(context.timezone)
        past_covs = build_calendar_covariates(prepared.past_ts, tz)
        future_ts = request.origin_utc + np.arange(1, horizon_steps + 1, dtype=np.int64) * INTERVAL_SECONDS
        future_covs = build_calendar_covariates(future_ts, tz)
    else:
        past_covs, future_covs = {}, {}
    return ChronosInferenceRequest(
        target=prepared.target,
        past_covariates=past_covs,
        future_covariates=future_covs,
        prediction_length=horizon_steps,
        quantile_levels=quantile_levels,
    )


def check_chronos_can_predict(
    horizon_seconds: int,
    *,
    available_history_seconds: int | None,
    max_native_horizon_seconds: int,
    min_valid_points: int,
) -> tuple[bool, str | None]:
    horizon, available = validate_can_predict_args(
        horizon_seconds, available_history_seconds=available_history_seconds
    )
    if horizon > max_native_horizon_seconds:
        return (False, f"horizon ({horizon}s) exceeds native cap ({max_native_horizon_seconds}s)")
    min_span = min_valid_points * INTERVAL_SECONDS
    if available is not None and available < min_span:
        return (False, f"available_history_seconds ({available}s) is < min_valid_points span ({min_span}s)")
    return (True, None)


def validate_chronos_common_config(
    *,
    model_id: str,
    device: str,
    lookback_seconds: int,
    max_context_steps: int,
    max_staleness_seconds: int,
    min_valid_points: int,
    normalize_by_active_entities: object,
    use_calendar_covariates: object,
    model_label: str,
) -> None:
    require_non_empty_str(model_id, "model_id", trimmed=True)
    require_non_empty_str(device, "device", trimmed=True)
    lb = require_aligned_span(lookback_seconds, "lookback_seconds", allow_zero=False)
    max_lb = max_context_steps * INTERVAL_SECONDS
    if lb > max_lb:
        raise ValueError(f"lookback_seconds ({lb}) exceeds {model_label} context limit ({max_lb})")
    stale = require_aligned_span(max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
    if stale > lb:
        raise ValueError("max_staleness_seconds must be <= lookback_seconds")
    min_pts = require_pos_int(min_valid_points, "min_valid_points")
    if min_pts > lb // INTERVAL_SECONDS:
        raise ValueError("min_valid_points must be <= lookback_seconds // INTERVAL_SECONDS")
    if not isinstance(normalize_by_active_entities, bool):
        raise ValueError(f"normalize_by_active_entities must be bool, got {normalize_by_active_entities!r}")
    if not isinstance(use_calendar_covariates, bool):
        raise ValueError(f"use_calendar_covariates must be bool, got {use_calendar_covariates!r}")
