from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from operator import attrgetter

import numpy as np
from numpy.typing import NDArray
from scipy import special

from forecast_common.validation import (
    require_finite_float,
    require_non_empty_str,
    require_pos_int,
)
from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._moirai_backend import DEFAULT_MOIRAI_MODEL_ID
from forecasting.models import ForecastContext, ForecastRequest, require_aligned_span

DEFAULT_CONTEXT_STEPS = 4096
DEFAULT_TAIL_DF = 4.0

_MIN_TAIL_DF = 2.0
_GET_TS = attrgetter("timestamp_utc")
_GET_LOAD = attrgetter("load_kw")
_GET_ENTITIES = attrgetter("active_entities")


@dataclass(frozen=True)
class MoiraiConfig:

    model_id: str = DEFAULT_MOIRAI_MODEL_ID
    context_steps: int = DEFAULT_CONTEXT_STEPS
    max_staleness_seconds: int = 3600
    min_history_points: int = 12
    normalize_by_active_entities: bool = True
    tail_df: float = DEFAULT_TAIL_DF

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        steps = require_pos_int(self.context_steps, "context_steps")
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        min_pts = require_pos_int(self.min_history_points, "min_history_points")
        if min_pts > steps:
            raise ValueError(f"min_history_points ({min_pts}) must be <= context_steps ({steps})")
        if stale >= steps * INTERVAL_SECONDS:
            raise ValueError(f"max_staleness_seconds ({stale}) must be < context_steps * {INTERVAL_SECONDS}s")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        df = require_finite_float(self.tail_df, "tail_df")
        if df <= _MIN_TAIL_DF:
            raise ValueError(f"tail_df must be > {_MIN_TAIL_DF}, got {df!r}")
        object.__setattr__(self, "tail_df", df)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MoiraiConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"MoiraiConfig payload must be a mapping, got {type(data).__name__}")
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid MoiraiConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class PreparedGrid:
    series: NDArray[np.float64]
    scale: float
    latest_timestamp_utc: int
    staleness_seconds: int
    valid_points: int


def prepare_dense_grid(
    context: ForecastContext,
    request: ForecastRequest,
    config: MoiraiConfig,
) -> PreparedGrid | None:
    earliest_utc = request.origin_utc - (config.context_steps - 1) * INTERVAL_SECONDS
    valid = [
        p for p in context.target.points
        if p.load_kw is not None and earliest_utc <= p.timestamp_utc <= context.as_of_utc
    ]
    if len(valid) < config.min_history_points:
        return None
    latest = valid[-1]
    staleness = request.origin_utc - latest.timestamp_utc
    if staleness > config.max_staleness_seconds:
        return None
    n_valid = len(valid)
    ts_arr = np.fromiter(map(_GET_TS, valid), dtype=np.int64, count=n_valid)
    vals = np.fromiter(map(_GET_LOAD, valid), dtype=np.float64, count=n_valid)
    if config.normalize_by_active_entities:
        vals = vals / np.fromiter(map(_GET_ENTITIES, valid), dtype=np.float64, count=n_valid)
        scale = float(latest.active_entities)
    else:
        scale = 1.0
    grid_start = int(ts_arr[0])
    grid_len = (request.origin_utc - grid_start) // INTERVAL_SECONDS + 1
    dense = np.full(grid_len, np.nan, dtype=np.float64)
    dense[(ts_arr - grid_start) // INTERVAL_SECONDS] = vals
    return PreparedGrid(dense, scale, latest.timestamp_utc, staleness, n_valid)


def validate_backend_quantiles(
    levels: tuple[float, ...],
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    if not isinstance(levels, tuple) or not levels:
        raise ValueError(f"MoiraiBackend returned empty/invalid quantile levels: {levels!r}")
    lvl_arr = np.asarray(levels, dtype=np.float64)
    if lvl_arr.ndim != 1 or not np.all((lvl_arr > 0.0) & (lvl_arr < 1.0)) or not np.all(np.diff(lvl_arr) > 0.0):
        raise ValueError(f"Quantile levels must be strictly ascending in (0, 1), got {levels!r}")
    val_arr = np.asarray(values, dtype=np.float64)
    if val_arr.ndim != 1 or val_arr.shape != lvl_arr.shape:
        raise ValueError(f"Quantile values shape {val_arr.shape!r} != levels shape {lvl_arr.shape!r}")
    if not np.all(np.isfinite(val_arr)):
        return None
    return lvl_arr, np.maximum.accumulate(val_arr)


def _extrapolate_upper_tail(
    levels: NDArray[np.float64],
    values: NDArray[np.float64],
    target_quantile: float,
    tail_df: float,
) -> float:
    anchor_q = float(levels[-1])
    q50 = float(np.interp(0.50, levels, values))
    q80 = float(np.interp(0.80, levels, values))
    q90 = float(np.interp(anchor_q, levels, values))
    t80 = float(special.stdtrit(tail_df, 0.80))
    t90 = float(special.stdtrit(tail_df, anchor_q))
    tq = float(special.stdtrit(tail_df, target_quantile))
    sigma_body = (q90 - q50) / t90 if t90 > 0.0 else 0.0
    sigma_edge = (q90 - q80) / (t90 - t80) if t90 > t80 else 0.0
    return q90 + max(sigma_body, sigma_edge, 0.0) * (tq - t90)


def _extrapolate_lower_tail(
    levels: NDArray[np.float64],
    values: NDArray[np.float64],
    target_quantile: float,
    tail_df: float,
) -> float:
    anchor_q = float(levels[0])
    q10 = float(np.interp(anchor_q, levels, values))
    q20 = float(np.interp(0.20, levels, values))
    q50 = float(np.interp(0.50, levels, values))
    t80 = float(special.stdtrit(tail_df, 0.80))
    t90 = float(special.stdtrit(tail_df, 1.0 - anchor_q))
    tq = float(special.stdtrit(tail_df, 1.0 - target_quantile))
    sigma_body = (q50 - q10) / t90 if t90 > 0.0 else 0.0
    sigma_edge = (q20 - q10) / (t90 - t80) if t90 > t80 else 0.0
    return q10 - max(sigma_body, sigma_edge, 0.0) * (tq - t90)


def resolve_target_quantile(
    levels: NDArray[np.float64],
    values: NDArray[np.float64],
    target_quantile: float,
    tail_df: float,
) -> tuple[float, str]:
    if target_quantile > float(levels[-1]):
        return _extrapolate_upper_tail(levels, values, target_quantile, tail_df), "student_t_upper"
    if target_quantile < float(levels[0]):
        return _extrapolate_lower_tail(levels, values, target_quantile, tail_df), "student_t_lower"
    return float(np.interp(target_quantile, levels, values)), "linear"
