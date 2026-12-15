from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.models import ForecastContext, require_quantile

MAX_CONTEXT_STEPS = 32_768
TIMESTRAL_QUANTILE_LEVELS: tuple[float, ...] = (
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
)
TAIL_METHODS: frozenset[str] = frozenset({"student_t", "pareto"})

_TWO_PI = 2.0 * math.pi
_PARETO_XI_MIN = 0.05
_PARETO_XI_MAX = 0.50
_PARETO_DEFAULT_XI = 0.22


@dataclass(frozen=True)
class TimestralQuantileForecast:

    quantile_levels: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.quantile_levels, tuple) or not self.quantile_levels:
            raise ValueError("quantile_levels must be a non-empty tuple of floats in (0, 1)")
        if not isinstance(self.values, tuple) or len(self.values) != len(self.quantile_levels):
            raise ValueError("values must be a tuple matching quantile_levels length")
        validated_q: list[float] = []
        prev_q = 0.0
        for q in self.quantile_levels:
            qf = require_quantile(q, "quantile_level")
            if qf <= prev_q:
                raise ValueError(f"quantile_levels must be strictly ascending: {prev_q} -> {qf}")
            validated_q.append(qf)
            prev_q = qf
        validated_v = tuple(require_finite_float(v, "quantile_value") for v in self.values)
        object.__setattr__(self, "quantile_levels", tuple(validated_q))
        object.__setattr__(self, "values", validated_v)


def _validate_covariate_array(arr: object, expected_len: int, name: str) -> None:
    if arr is None:
        return
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D numpy array")
    if arr.shape[1] != expected_len:
        raise ValueError(f"{name} time axis must be {expected_len}, got {arr.shape[1]}")


@dataclass(frozen=True)
class TimestralInferenceInput:

    model_id: str
    context_values: NDArray[np.float32]
    prediction_length: int
    known_covariates: NDArray[np.float32] | None = None
    past_covariates: NDArray[np.float32] | None = None
    device: str = "cpu"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_non_empty_str(self.model_id, "model_id", trimmed=True))
        require_pos_int(self.prediction_length, "prediction_length")
        object.__setattr__(self, "device", require_non_empty_str(self.device, "device", trimmed=True))
        if not isinstance(self.local_files_only, bool):
            raise ValueError(f"local_files_only must be bool, got {self.local_files_only!r}")
        if not isinstance(self.context_values, np.ndarray) or self.context_values.ndim != 1 or self.context_values.size == 0:
            raise ValueError("context_values must be a non-empty 1D numpy array")
        _validate_covariate_array(self.known_covariates, self.context_values.size + self.prediction_length, "known_covariates")
        _validate_covariate_array(self.past_covariates, self.context_values.size, "past_covariates")


class TimestralBackend(ABC):

    @abstractmethod
    def predict_quantiles(self, inputs: TimestralInferenceInput) -> TimestralQuantileForecast: ...

    def predict_quantiles_batch(
        self, inputs_batch: Sequence[TimestralInferenceInput]
    ) -> list[TimestralQuantileForecast]:
        return [self.predict_quantiles(inp) for inp in inputs_batch]


def materialize_context_grid(
    context: ForecastContext, max_steps: int, normalize_by_active_entities: bool
) -> tuple[int, NDArray[np.float32], int]:
    grid_end_utc = context.as_of_utc
    dense = context.target.as_dense_grid()
    if not dense:
        return grid_end_utc + INTERVAL_SECONDS, np.empty(0, dtype=np.float32), 0
    raw_start = dense[0].timestamp_utc
    total_steps = (grid_end_utc - raw_start) // INTERVAL_SECONDS + 1
    if total_steps > max_steps:
        drop = total_steps - max_steps
        dense = dense[drop:] if drop < len(dense) else ()
        grid_start_utc = grid_end_utc - (max_steps - 1) * INTERVAL_SECONDS
        n_steps = max_steps
    else:
        grid_start_utc = raw_start
        n_steps = total_steps
    values = np.full(n_steps, np.nan, dtype=np.float32)
    valid_count = 0
    for pt in dense:
        if pt.load_kw is None or pt.timestamp_utc > grid_end_utc:
            continue
        idx = (pt.timestamp_utc - grid_start_utc) // INTERVAL_SECONDS
        if 0 <= idx < n_steps:
            values[idx] = pt.load_kw / pt.active_entities if normalize_by_active_entities else pt.load_kw
            valid_count += 1
    return grid_start_utc, values, valid_count


def build_calendar_covariates(start_utc: int, total_steps: int, tz_name: str) -> NDArray[np.float32]:
    tz = ZoneInfo(tz_name)
    cov = np.empty((5, total_steps), dtype=np.float32)
    for i in range(total_steps):
        dt = datetime.fromtimestamp(start_utc + i * INTERVAL_SECONDS, tz=tz)
        tod_frac = (dt.hour * 60 + dt.minute) / 1440.0
        tod_angle = _TWO_PI * tod_frac
        dow_angle = _TWO_PI * ((dt.weekday() + tod_frac) / 7.0)
        cov[0, i], cov[1, i] = math.sin(tod_angle), math.cos(tod_angle)
        cov[2, i], cov[3, i] = math.sin(dow_angle), math.cos(dow_angle)
        cov[4, i] = 1.0 if dt.weekday() >= 5 else 0.0
    return cov


def build_past_covariates(
    context: ForecastContext, grid_start_utc: int, n_steps: int
) -> NDArray[np.float32] | None:
    if not context.target.covariates or n_steps == 0:
        return None
    limit_utc = min(grid_start_utc + (n_steps - 1) * INTERVAL_SECONDS, context.as_of_utc)
    cov = np.full((len(context.target.covariates), n_steps), np.nan, dtype=np.float32)
    for row_idx, (_, pts) in enumerate(context.target.covariates):
        for pt in pts:
            if grid_start_utc <= pt.timestamp_utc <= limit_utc:
                cov[row_idx, (pt.timestamp_utc - grid_start_utc) // INTERVAL_SECONDS] = pt.value
    return cov


def _extrapolate_student_t(
    target_q: float, q50: float, q95: float, q_hi: float, hi_level: float, df: float
) -> float:
    if q_hi <= q50:
        return q_hi
    mid_level = min(0.95, hi_level - 1e-6)
    t_hi, t_mid, t_target = float(student_t.ppf(hi_level, df)), float(student_t.ppf(mid_level, df)), float(student_t.ppf(target_q, df))
    sigma_body = (q_hi - q50) / t_hi if t_hi > 0.0 else 0.0
    sigma_tail = (q_hi - q95) / (t_hi - t_mid) if t_hi > t_mid else 0.0
    return q_hi + max(sigma_tail, sigma_body) * (t_target - t_hi)


def _extrapolate_pareto(
    target_q: float, q50: float, q95: float, q_hi: float, hi_level: float
) -> float:
    s_hi = q_hi - q50
    if s_hi <= 0.0:
        return q_hi
    s_95 = q95 - q50
    mid_level = min(0.95, hi_level - 1e-6)
    if s_95 > 0.0 and s_hi > s_95:
        xi_raw = math.log(s_hi / s_95) / math.log((1.0 - mid_level) / (1.0 - hi_level))
        xi = min(_PARETO_XI_MAX, max(_PARETO_XI_MIN, xi_raw))
    else:
        xi = _PARETO_DEFAULT_XI
    return q50 + s_hi * math.pow((1.0 - hi_level) / (1.0 - target_q), xi)


def _extrapolate_upper(
    target_q: float, q50: float, q95: float, q_hi: float, hi_level: float, tail_method: str, student_t_df: float
) -> float:
    if tail_method == "pareto":
        return _extrapolate_pareto(target_q, q50, q95, q_hi, hi_level)
    return _extrapolate_student_t(target_q, q50, q95, q_hi, hi_level, student_t_df)


def extract_target_quantile(
    forecast: TimestralQuantileForecast, target_quantile: float, *, tail_method: str, student_t_df: float
) -> tuple[float, bool, float, float, float]:
    levels = np.asarray(forecast.quantile_levels, dtype=np.float64)
    vals = np.maximum.accumulate(np.asarray(forecast.values, dtype=np.float64))
    q50, q95 = float(np.interp(0.50, levels, vals)), float(np.interp(0.95, levels, vals))
    q_hi, hi_level, lo_level = float(vals[-1]), float(levels[-1]), float(levels[0])
    if lo_level <= target_quantile <= hi_level:
        return float(np.interp(target_quantile, levels, vals)), False, q50, q95, q_hi
    if target_quantile > hi_level:
        pred = _extrapolate_upper(target_quantile, q50, q95, q_hi, hi_level, tail_method, student_t_df)
        return pred, True, q50, q95, q_hi
    q05 = float(np.interp(0.05, levels, vals))
    pred = -_extrapolate_upper(1.0 - target_quantile, -q50, -q05, -float(vals[0]), 1.0 - lo_level, tail_method, student_t_df)
    return pred, True, q50, q95, q_hi
