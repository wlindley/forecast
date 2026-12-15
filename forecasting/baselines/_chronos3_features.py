from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._chronos3_backend import (
    CHRONOS3_NATIVE_QUANTILES,
    DEFAULT_DEVICE,
    DEFAULT_MODEL_ID,
)
from forecasting.models import ForecastContext, HistoryPoint, require_aligned_span

MAX_CONTEXT_STEPS = 32_768
MAX_LOOKBACK_SECONDS = MAX_CONTEXT_STEPS * INTERVAL_SECONDS
DEFAULT_CONTEXT_STEPS = 512
DEFAULT_LOOKBACK_SECONDS = DEFAULT_CONTEXT_STEPS * INTERVAL_SECONDS
DEFAULT_MAX_STALENESS_SECONDS = 3_600
DEFAULT_MIN_VALID_POINTS = 24

_SECONDS_PER_DAY = 86_400
_QUANTILE_TOL = 1e-9
_CALENDAR_COVARIATE_NAMES: tuple[str, ...] = ("tod_sin", "tod_cos", "dow_sin", "dow_cos", "is_weekend")


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


@dataclass(frozen=True)
class Chronos3Config:

    model_id: str = DEFAULT_MODEL_ID
    device: str = DEFAULT_DEVICE
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    max_staleness_seconds: int = DEFAULT_MAX_STALENESS_SECONDS
    min_valid_points: int = DEFAULT_MIN_VALID_POINTS
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        if lb > MAX_LOOKBACK_SECONDS:
            raise ValueError(f"lookback_seconds ({lb}) must be <= {MAX_LOOKBACK_SECONDS}")
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        min_pts = require_pos_int(self.min_valid_points, "min_valid_points")
        max_pts = lb // INTERVAL_SECONDS
        if min_pts > max_pts:
            raise ValueError(f"min_valid_points ({min_pts}) must be <= lookback_steps ({max_pts})")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        _require_bool(self.use_calendar_covariates, "use_calendar_covariates")

    @property
    def max_context_steps(self) -> int:
        return min(self.lookback_seconds // INTERVAL_SECONDS, MAX_CONTEXT_STEPS)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Chronos3Config:
        if not isinstance(data, Mapping):
            raise ValueError(f"Chronos3Config must be a mapping, got {type(data).__name__}")
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid Chronos3Config keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


def resolve_config(config: Chronos3Config | None, overrides: Mapping[str, object]) -> Chronos3Config:
    if config is not None and not isinstance(config, Chronos3Config):
        raise TypeError(f"config must be Chronos3Config, got {type(config).__name__}")
    base = config if config is not None else Chronos3Config()
    if not overrides:
        return base
    unknown = set(overrides) - {f.name for f in fields(Chronos3Config)}
    if unknown:
        raise ValueError(f"Unknown Chronos3Config parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return Chronos3Config.from_dict(merged)


def resolve_quantile_plan(target_quantile: float) -> tuple[tuple[float, ...], float, str]:
    grid = CHRONOS3_NATIVE_QUANTILES
    if target_quantile <= grid[0]:
        mode = "native" if abs(target_quantile - grid[0]) <= _QUANTILE_TOL else "clamped"
        return (grid[0],), 0.0, mode
    if target_quantile >= grid[-1]:
        mode = "native" if abs(target_quantile - grid[-1]) <= _QUANTILE_TOL else "clamped"
        return (grid[-1],), 0.0, mode
    idx = bisect_left(grid, target_quantile)
    if abs(grid[idx] - target_quantile) <= _QUANTILE_TOL:
        return (grid[idx],), 0.0, "native"
    if idx > 0 and abs(grid[idx - 1] - target_quantile) <= _QUANTILE_TOL:
        return (grid[idx - 1],), 0.0, "native"
    q_lo, q_hi = grid[idx - 1], grid[idx]
    weight = (target_quantile - q_lo) / (q_hi - q_lo)
    return (q_lo, q_hi), weight, "interpolated"


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def _local_utc_offsets(ts_utc: NDArray[np.int64], tz: ZoneInfo) -> NDArray[np.int64]:
    utc_days = ts_utc // _SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    bound_offs = [_utc_offset_seconds(d * _SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array([_utc_offset_seconds(int(t), tz) for t in ts_utc[mask]], dtype=np.int64)
    return offsets


def build_calendar_covariates(ts_utc: NDArray[np.int64], tz: ZoneInfo) -> dict[str, NDArray[np.float64]]:
    if ts_utc.size == 0:
        return {name: np.empty(0, dtype=np.float64) for name in _CALENDAR_COVARIATE_NAMES}
    local_sec = ts_utc + _local_utc_offsets(ts_utc, tz)
    local_day = local_sec // _SECONDS_PER_DAY
    tod_frac = (local_sec % _SECONDS_PER_DAY).astype(np.float64) / float(_SECONDS_PER_DAY)
    dow = (local_day + 3) % 7
    tod_angle = (2.0 * math.pi) * tod_frac
    dow_angle = (2.0 * math.pi) * ((dow.astype(np.float64) + tod_frac) / 7.0)
    return {
        "tod_sin": np.sin(tod_angle),
        "tod_cos": np.cos(tod_angle),
        "dow_sin": np.sin(dow_angle),
        "dow_cos": np.cos(dow_angle),
        "is_weekend": (dow >= 5).astype(np.float64),
    }


def _grid_values(points: tuple[HistoryPoint, ...], normalize: bool) -> NDArray[np.float64]:
    vals = np.full(len(points), np.nan, dtype=np.float64)
    for idx, pt in enumerate(points):
        if pt.load_kw is not None:
            vals[idx] = pt.load_kw / float(pt.active_entities) if normalize else pt.load_kw
    return vals


def materialize_target_grid(
    context: ForecastContext,
    origin_utc: int,
    max_steps: int,
    normalize: bool,
) -> tuple[NDArray[np.int64], NDArray[np.float64], int]:
    dense = context.target.as_dense_grid()
    if not dense:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 0
    gap_steps = max(0, (origin_utc - dense[-1].timestamp_utc) // INTERVAL_SECONDS)
    keep = max(0, max_steps - gap_steps)
    tail = dense[-keep:] if keep > 0 else ()
    n_pad = min(gap_steps, max_steps)
    n_total = len(tail) + n_pad
    ts_start = origin_utc - (n_total - 1) * INTERVAL_SECONDS
    past_ts = ts_start + np.arange(n_total, dtype=np.int64) * INTERVAL_SECONDS
    target = np.full(n_total, np.nan, dtype=np.float64)
    if tail:
        target[: len(tail)] = _grid_values(tail, normalize)
    valid_count = int(np.sum(~np.isnan(target)))
    return past_ts, target, valid_count


def extract_scalar_prediction(
    q_preds: NDArray[np.float64], h_steps: int, n_levels: int, weight: float, scale: float
) -> float | None:
    if q_preds.ndim != 2 or q_preds.shape != (h_steps, n_levels):
        raise ValueError(f"Backend returned shape {q_preds.shape}, expected {(h_steps, n_levels)}")
    row = q_preds[h_steps - 1]
    raw_val = float(row[0]) if n_levels == 1 else float(row[0] + weight * (row[1] - row[0]))
    if not math.isfinite(raw_val):
        return None
    scaled = raw_val * scale
    return scaled if math.isfinite(scaled) else None
