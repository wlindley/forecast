"""Zero-fit diurnal-ratio forecaster with weighted conformal residual calibration.

User docs:
    Construct `DiurnalRatioForecaster(config=...)` (or via
    `default_registry().create("diurnal_ratio", params)`) to forecast 5-minute
    electrical load by scaling a local-timezone weekday/weekend diurnal median
    profile with the current pre-origin load ratio (falling back to an additive
    level shift on zero/negative loads) and adding a recency-weighted conformal
    upper-tail margin. Persist with `DiurnalRatioCodec` via `ForecasterStore`.

Maintainer docs:
    Depends only on stdlib, `numpy`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`. Uses a fast
    exact `zoneinfo.ZoneInfo` day-boundary offset projection (refining per-tick
    only on DST transition days), vectorized NaN-ignoring medians, and strictly
    causal prior-day profiles `S_{<day(s)}` for trailing residual calibration.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.models import require_aligned_span

DIURNAL_RATIO_MODEL_NAME = "diurnal_ratio"
DIURNAL_RATIO_MODEL_VERSION = "1"
DIURNAL_RATIO_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MIN_DAYTYPE_SAMPLES = 3
_MAD_TO_SIGMA = 1.4826
_SIGMA_FLOOR = 1e-6
_EPS_FLOOR = 1e-6
_EPS_SCALE_FRAC = 0.05
_SLOT_ROWS = np.arange(_SLOTS_PER_DAY, dtype=np.int32)


@dataclass(frozen=True)
class DiurnalRatioConfig:
    """Immutable configuration for `DiurnalRatioForecaster`."""

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    normalize_by_active_entities: bool = True
    ratio_window_seconds: int = 3600
    damping_half_life_seconds: int = 10800
    min_ratio: float = 0.25
    max_ratio: float = 4.0
    calibration_window_seconds: int = 28 * _SECONDS_PER_DAY
    calibration_stride_seconds: int = 1800
    weight_half_life_seconds: int = 14 * _SECONDS_PER_DAY
    min_calibration_samples: int = 24

    def __post_init__(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        win = require_aligned_span(self.ratio_window_seconds, "ratio_window_seconds", allow_zero=False)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        if stale > lb or win > lb:
            raise ValueError("max_staleness_seconds and ratio_window_seconds must be <= lookback_seconds")
        require_pos_int(self.damping_half_life_seconds, "damping_half_life_seconds")
        min_r = require_finite_float(self.min_ratio, "min_ratio")
        max_r = require_finite_float(self.max_ratio, "max_ratio")
        if not (0.0 < min_r <= 1.0 <= max_r):
            raise ValueError(f"Expected 0 < min_ratio <= 1.0 <= max_ratio, got [{min_r}, {max_r}]")
        object.__setattr__(self, "min_ratio", min_r)
        object.__setattr__(self, "max_ratio", max_r)
        require_aligned_span(self.calibration_window_seconds, "calibration_window_seconds", allow_zero=False)
        require_aligned_span(self.calibration_stride_seconds, "calibration_stride_seconds", allow_zero=False)
        require_pos_int(self.weight_half_life_seconds, "weight_half_life_seconds")
        require_pos_int(self.min_calibration_samples, "min_calibration_samples")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> DiurnalRatioConfig:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid DiurnalRatioConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _HistoryArrays:
    ts_start: int
    dense_z: NDArray[np.float64]
    dense_local_day: NDArray[np.int64]
    dense_day_type: NDArray[np.int8]
    dense_tod_slot: NDArray[np.int16]
    last_valid_idx: NDArray[np.int32]
    day_origin: int
    day_grid: NDArray[np.float64]
    day_is_weekend: NDArray[np.bool_]
    grid_has_nan: bool
    scale: float
    eps: float


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def _project_local_time(
    ts_utc: NDArray[np.int64], tz: ZoneInfo
) -> tuple[NDArray[np.int64], NDArray[np.int8], NDArray[np.int16]]:
    """Map UTC epoch seconds to exact `(local_day, day_type, tod_slot)` via `ZoneInfo`."""
    if ts_utc.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int16)
    utc_days = ts_utc // _SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    # Sample UTC offset at UTC day boundaries; refine per-tick only on DST transition days.
    bound_offs = [_utc_offset_seconds(d * _SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array([_utc_offset_seconds(int(t), tz) for t in ts_utc[mask]], dtype=np.int64)
    local_sec = ts_utc + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    # Unix epoch 1970-01-01 was Thursday (weekday=3), so (local_day + 3) % 7 gives Mon=0..Sun=6.
    day_type = (((local_day + 3) % 7) >= 5).astype(np.int8)
    tod_slot = ((local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.int16)
    return local_day, day_type, tod_slot


def _row_median_and_count(
    mat: NDArray[np.float64], *, check_nan: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Compute NaN-ignoring row medians and valid counts for a 2D array."""
    n_rows, n_cols = mat.shape
    if n_cols == 0:
        return np.full(n_rows, np.nan, dtype=np.float64), np.zeros(n_rows, dtype=np.int32)
    sorted_m = np.sort(mat, axis=1)
    if not check_nan or not np.isnan(sorted_m[:, -1]).any():
        lo, hi = (n_cols - 1) // 2, n_cols // 2
        med = sorted_m[:, lo] if lo == hi else 0.5 * (sorted_m[:, lo] + sorted_m[:, hi])
        return med, np.full(n_rows, n_cols, dtype=np.int32)
    counts = np.sum(~np.isnan(sorted_m), axis=1, dtype=np.int32)
    rows = _SLOT_ROWS if n_rows == _SLOTS_PER_DAY else np.arange(n_rows, dtype=np.int32)
    lo_a, hi_a = np.maximum(counts - 1, 0) // 2, counts // 2
    return np.where(counts > 0, 0.5 * (sorted_m[rows, lo_a] + sorted_m[rows, hi_a]), np.nan), counts


def _build_day_grid(
    local_day: NDArray[np.int64], tod_slot: NDArray[np.int16], z: NDArray[np.float64]
) -> tuple[int, NDArray[np.float64], NDArray[np.bool_], bool]:
    """Aggregate valid observations into a `(288, n_days)` slot-by-local-day matrix."""
    day_origin = int(local_day.min())
    n_days = int(local_day.max()) - day_origin + 1
    flat = tod_slot.astype(np.int64) * n_days + (local_day - day_origin)
    counts = np.bincount(flat, minlength=_SLOTS_PER_DAY * n_days).reshape(_SLOTS_PER_DAY, n_days)
    sums = np.bincount(flat, weights=z, minlength=_SLOTS_PER_DAY * n_days).reshape(_SLOTS_PER_DAY, n_days)
    has_nan = bool((counts == 0).any())
    grid = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan) if has_nan else sums / counts
    is_weekend = (((np.arange(day_origin, day_origin + n_days) + 3) % 7) >= 5)
    return day_origin, grid, is_weekend, has_nan
