from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.models import ForecastContext
from forecasting.trainable._series import (
    CausalDiurnalTracker,
    DiurnalProfile,
    SLOTS_PER_DAY,
    compute_series_robust_scale,
    extract_series_grid,
    local_bucket_for_ts,
    local_time_features,
)

FEATURE_NAMES: tuple[str, ...] = (
    "sin_tod_1", "cos_tod_1", "sin_tod_2", "cos_tod_2", "sin_tod_3", "cos_tod_3",
    "sin_dow_1", "cos_dow_1", "is_weekend",
    "cur_resid", "seasonal_delta", "lag_15m_diff", "lag_1h_diff",
    "lag_6h_diff", "lag_24h_diff", "lag_7d_diff",
    "roll_1h_mean_diff", "roll_1h_std", "roll_24h_mean_diff", "roll_24h_std",
    "roll_7d_std", "ramp_30m", "log_horizon_hours",
)
NUM_FEATURES = len(FEATURE_NAMES)
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, slots=True)
class DirectHorizonDataset:

    features: NDArray[np.float64]
    targets: NDArray[np.float64]
    timestamps_utc: NDArray[np.int64]
    baselines: NDArray[np.float64]
    scales: NDArray[np.float64]
    series_indices: NDArray[np.intp]


def _safe_lag_diff(values: NDArray[np.float64], idx: int, lag_steps: int, cur: float, scale: float) -> float:
    j = idx - lag_steps
    if j < 0 or not math.isfinite(float(values[j])):
        return 0.0
    return (cur - float(values[j])) / scale


def _safe_window_stats(
    values: NDArray[np.float64], idx: int, window_steps: int, cur: float, scale: float
) -> tuple[float, float]:
    lo = max(0, idx - window_steps + 1)
    seg = values[lo : idx + 1]
    valid = seg[np.isfinite(seg)]
    if valid.size == 0:
        return 0.0, 0.0
    mean_diff = (cur - float(np.mean(valid))) / scale
    std_val = float(np.std(valid)) / scale if valid.size >= 2 else 0.0
    return mean_diff, std_val


def _safe_ramp(values: NDArray[np.float64], idx: int, steps: int, scale: float) -> float:
    lo = max(0, idx - steps)
    seg = values[lo : idx + 1]
    valid_idx = np.flatnonzero(np.isfinite(seg))
    if valid_idx.size < 2:
        return 0.0
    dt = float(valid_idx[-1] - valid_idx[0])
    return float(seg[valid_idx[-1]] - seg[valid_idx[0]]) / (dt * scale)


def _calendar_part(tgt_tod: int, tgt_dow: int) -> list[float]:
    tod_frac = float(tgt_tod) / float(SLOTS_PER_DAY)
    dow_frac = (float(tgt_dow) + tod_frac) / 7.0
    return [
        math.sin(_TWO_PI * tod_frac), math.cos(_TWO_PI * tod_frac),
        math.sin(2.0 * _TWO_PI * tod_frac), math.cos(2.0 * _TWO_PI * tod_frac),
        math.sin(3.0 * _TWO_PI * tod_frac), math.cos(3.0 * _TWO_PI * tod_frac),
        math.sin(_TWO_PI * dow_frac), math.cos(_TWO_PI * dow_frac),
        1.0 if tgt_dow >= 5 else 0.0,
    ]


def _assemble_feature_vector(
    values: NDArray[np.float64],
    idx: int,
    horizon_seconds: int,
    tgt_tod: int,
    tgt_dow: int,
    seas_orig: float,
    seas_tgt: float,
    robust_scale: float,
) -> tuple[NDArray[np.float64], float]:
    cur = float(values[idx])
    baseline = seas_tgt + (cur - seas_orig) * math.exp(-float(horizon_seconds) / 21_600.0)
    m1h, s1h = _safe_window_stats(values, idx, 12, cur, robust_scale)
    m24h, s24h = _safe_window_stats(values, idx, 288, cur, robust_scale)
    _, s7d = _safe_window_stats(values, idx, 2016, cur, robust_scale)
    lag_part = [
        (cur - seas_orig) / robust_scale, (seas_tgt - seas_orig) / robust_scale,
        _safe_lag_diff(values, idx, 3, cur, robust_scale), _safe_lag_diff(values, idx, 12, cur, robust_scale),
        _safe_lag_diff(values, idx, 72, cur, robust_scale), _safe_lag_diff(values, idx, 288, cur, robust_scale),
        _safe_lag_diff(values, idx, 2016, cur, robust_scale),
        m1h, s1h, m24h, s24h, s7d,
        _safe_ramp(values, idx, 6, robust_scale), math.log1p(float(horizon_seconds) / 3600.0),
    ]
    return np.array(_calendar_part(tgt_tod, tgt_dow) + lag_part, dtype=np.float64), baseline


def build_feature_vector(
    values: NDArray[np.float64],
    idx: int,
    origin_ts: int,
    horizon_seconds: int,
    tz: ZoneInfo,
    profile: DiurnalProfile,
    robust_scale: float,
) -> tuple[NDArray[np.float64], float]:
    orig_bucket, _, _, _ = local_bucket_for_ts(origin_ts, tz)
    tgt_bucket, tgt_tod, tgt_dow, _ = local_bucket_for_ts(origin_ts + horizon_seconds, tz)
    return _assemble_feature_vector(
        values, idx, horizon_seconds, tgt_tod, tgt_dow,
        float(profile.buckets[orig_bucket]), float(profile.buckets[tgt_bucket]), robust_scale,
    )


def default_train_stride_seconds(horizon_seconds: int) -> int:
    if horizon_seconds <= 3600:
        return 1800
    if horizon_seconds <= 7 * 86_400:
        return 3600
    return 10_800


@dataclass(slots=True)
class _DatasetBuilder:
    feats: list[NDArray[np.float64]]
    tgts: list[float]
    ts: list[int]
    bases: list[float]
    scales: list[float]
    sidx: list[int]

    def append_row(
        self, row: NDArray[np.float64], target: float, origin_ts: int,
        baseline: float, scale: float, series_index: int,
    ) -> None:
        self.feats.append(row)
        self.tgts.append(target)
        self.ts.append(origin_ts)
        self.bases.append(baseline)
        self.scales.append(scale)
        self.sidx.append(series_index)

    def to_dataset(self) -> DirectHorizonDataset:
        if not self.feats:
            return DirectHorizonDataset(
                np.empty((0, NUM_FEATURES), dtype=np.float64), np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp),
            )
        return DirectHorizonDataset(
            np.vstack(self.feats), np.asarray(self.tgts, dtype=np.float64),
            np.asarray(self.ts, dtype=np.int64), np.asarray(self.bases, dtype=np.float64),
            np.asarray(self.scales, dtype=np.float64), np.asarray(self.sidx, dtype=np.intp),
        )


def _advance_tracker(
    tracker: CausalDiurnalTracker,
    tod_slots: NDArray[np.intp],
    is_weekend: NDArray[np.intp],
    values: NDArray[np.float64],
    start_idx: int,
    end_excl: int,
) -> None:
    for k in range(start_idx, end_excl):
        tracker.add(int(tod_slots[k]), int(is_weekend[k]), float(values[k]))


def _append_context_rows(
    acc: _DatasetBuilder, context: ForecastContext, series_index: int,
    horizon_seconds: int, lookback_seconds: int, stride_steps: int, normalize_by_active_entities: bool,
) -> None:
    grid = extract_series_grid(context, lookback_seconds, normalize_by_active_entities)
    h_steps = horizon_seconds // INTERVAL_SECONDS
    if grid.values.size <= h_steps + SLOTS_PER_DAY:
        return
    lt = local_time_features(grid.timestamps_utc, ZoneInfo(context.timezone))
    tracker = CausalDiurnalTracker()
    cursor, last_scale_idx, r_scale = 0, -SLOTS_PER_DAY, 1.0
    for idx in range(SLOTS_PER_DAY, grid.values.size - h_steps, stride_steps):
        _advance_tracker(tracker, lt.tod_slots, lt.is_weekend, grid.values, cursor, idx + 1)
        cursor = idx + 1
        cur, fut = float(grid.values[idx]), float(grid.values[idx + h_steps])
        if not (math.isfinite(cur) and math.isfinite(fut)):
            continue
        if idx - last_scale_idx >= SLOTS_PER_DAY:
            r_scale = compute_series_robust_scale(grid.values[: idx + 1])
            last_scale_idx = idx
        orig_b = int(lt.is_weekend[idx]) * SLOTS_PER_DAY + int(lt.tod_slots[idx])
        tgt_i = idx + h_steps
        tgt_b = int(lt.is_weekend[tgt_i]) * SLOTS_PER_DAY + int(lt.tod_slots[tgt_i])
        row, baseline = _assemble_feature_vector(
            grid.values, idx, horizon_seconds, int(lt.tod_slots[tgt_i]), int(lt.dow[tgt_i]),
            tracker.lookup(orig_b), tracker.lookup(tgt_b), r_scale,
        )
        acc.append_row(row, (fut - baseline) / r_scale, int(grid.timestamps_utc[idx]), baseline, r_scale, series_index)


def build_direct_dataset(
    contexts: Sequence[ForecastContext],
    *,
    horizon_seconds: int,
    lookback_seconds: int,
    stride_seconds: int | None = None,
    normalize_by_active_entities: bool = True,
) -> DirectHorizonDataset:
    eff_stride = default_train_stride_seconds(horizon_seconds) if stride_seconds is None else stride_seconds
    stride_steps = max(1, eff_stride // INTERVAL_SECONDS)
    acc = _DatasetBuilder([], [], [], [], [], [])
    for s_i, ctx in enumerate(contexts):
        _append_context_rows(
            acc, ctx, s_i, horizon_seconds, lookback_seconds, stride_steps, normalize_by_active_entities
        )
    return acc.to_dataset()
