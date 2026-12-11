"""Pluggable Monte Carlo synthetic load time-series generators and stress helpers.

User docs:
    Fit a `SyntheticSeriesGenerator` (e.g. `MstlBlockBootstrapGenerator` or
    `EmpiricalCopulaGenerator`, or obtain one from `default_generator_registry()`)
    on a leak-free `SeriesHistory` to produce an immutable
    `FittedSeriesDistribution`, then call `sample(..., seed=..., stress=...)` to
    generate deterministic `InMemorySeriesData` trajectories compatible with
    `InMemoryContextLoader` and `TrainableForecaster.fit()`.

Maintainer docs:
    Depends strictly on stdlib, scientific stack (`numpy`, `scipy`, `statsmodels`,
    `arch`), and public package entrypoints (`forecast_common.validation`,
    `forecast_data`, `forecasting`, `backtesting.specs`). All calibration fits
    operate exclusively on `[history.start_utc, history.as_of_utc]` without
    mutating inputs, and all state stored inside `FittedSeriesDistribution` is
    immutable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtesting.specs import StressConfig
from forecast_common.validation import require_non_neg_int, require_pos_int, require_timezone
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp, validate_identifier
from forecasting import HistoryPoint, InMemorySeriesData, SeriesHistory, SeriesRef, require_aligned_span

MIN_CALIBRATION_VALID_POINTS = 288
DAILY_STEPS = 288
WEEKLY_STEPS = 2016
MIN_BLOCK_LENGTH = 6
MAX_BLOCK_LENGTH = 288
DEFAULT_AR_ORDER = 6


@dataclass(frozen=True)
class FittedSeriesDistribution:
    """Immutable calibrated distribution produced by a `SyntheticSeriesGenerator`."""

    series: SeriesRef
    timezone: str
    generator_name: str
    calibration_start_utc: int
    calibration_as_of_utc: int
    valid_point_count: int
    state: Any

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        require_timezone(self.timezone)
        validate_identifier(self.generator_name, "generator_name")
        validate_5m_timestamp(self.calibration_start_utc)
        validate_5m_timestamp(self.calibration_as_of_utc)
        if self.calibration_start_utc > self.calibration_as_of_utc:
            raise ValueError(
                f"calibration_start_utc ({self.calibration_start_utc}) must be <= "
                f"calibration_as_of_utc ({self.calibration_as_of_utc})"
            )
        require_pos_int(self.valid_point_count, "valid_point_count")
        if self.state is None:
            raise ValueError("state must not be None")

    @property
    def calibration_duration_seconds(self) -> int:
        return self.calibration_as_of_utc - self.calibration_start_utc + INTERVAL_SECONDS


class SyntheticSeriesGenerator(ABC):
    """Abstract base class for pluggable leak-free synthetic load generators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier slug matching `MonteCarloSpec.generator`."""

    @abstractmethod
    def fit(self, history: SeriesHistory, timezone: str) -> FittedSeriesDistribution:
        """Calibrate an immutable distribution strictly within `history` bounds."""

    @abstractmethod
    def sample(
        self,
        dist: FittedSeriesDistribution,
        *,
        start_utc: int,
        duration_seconds: int,
        seed: int,
        stress: StressConfig | None = None,
    ) -> InMemorySeriesData:
        """Draw a deterministic synthetic trajectory over `[start_utc, start_utc + duration_seconds)`."""


def _build_missing_mask(n: int, stress: StressConfig, rng: np.random.Generator) -> NDArray[np.bool_]:
    mask = np.zeros(n, dtype=np.bool_)
    if n == 0 or stress.missingness_rate == 0.0:
        return mask
    if stress.outage_block_steps == 0:
        return np.asarray(rng.random(n) < stress.missingness_rate, dtype=np.bool_)
    block = min(stress.outage_block_steps, n)
    # Exact marginal coverage per slot: 1 - (1 - p_start)**block == missingness_rate.
    p_start = 1.0 - (1.0 - stress.missingness_rate) ** (1.0 / block)
    starts = rng.random(n + block - 1) < p_start
    for idx in np.flatnonzero(starts):
        lo = max(0, int(idx) - block + 1)
        hi = min(n, int(idx) + 1)
        mask[lo:hi] = True
    return mask


def apply_stress(
    values: ArrayLike,
    baseline: ArrayLike,
    stress: StressConfig,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Apply residual scaling, upper-tail boost, level shift, and missingness stress."""
    if not isinstance(stress, StressConfig):
        raise ValueError(f"stress must be StressConfig, got {stress!r}")
    if not isinstance(rng, np.random.Generator):
        raise ValueError(f"rng must be numpy.random.Generator, got {rng!r}")
    vals = np.asarray(values, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    if vals.ndim != 1 or base.ndim != 1 or vals.shape != base.shape:
        raise ValueError(f"values {vals.shape} and baseline {base.shape} must be 1D arrays of equal length")
    if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(base))):
        raise ValueError("values and baseline must contain only finite floats")
    deviations = (vals - base) * stress.residual_scale
    if stress.upper_tail_boost > 1.0:
        positive = deviations[deviations > 0.0]
        if positive.size > 0:
            threshold = float(np.quantile(positive, 0.90))
            deviations = np.where(
                deviations > threshold,
                threshold + (deviations - threshold) * stress.upper_tail_boost,
                deviations,
            )
    stressed = base + deviations + stress.level_shift_kw
    return stressed, _build_missing_mask(int(vals.size), stress, rng)


def _local_calendar_slots(
    timestamps: NDArray[np.int64], tz_name: str
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    zone = ZoneInfo(tz_name)
    n = int(timestamps.size)
    weekdays = np.empty(n, dtype=np.int64)
    slots = np.empty(n, dtype=np.int64)
    for i, ts in enumerate(timestamps):
        local = datetime.fromtimestamp(int(ts), tz=zone)
        weekdays[i] = local.weekday()
        slots[i] = local.hour * 12 + local.minute // 5
    return weekdays, slots


def _slot_means(
    values: NDArray[np.float64],
    slots: NDArray[np.int64],
    num_slots: int,
    *,
    fallback: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    sums = np.zeros(num_slots, dtype=np.float64)
    counts = np.zeros(num_slots, dtype=np.int64)
    np.add.at(sums, slots, values)
    np.add.at(counts, slots, 1)
    means = (
        np.full(num_slots, float(fallback), dtype=np.float64)
        if isinstance(fallback, (int, float))
        else np.asarray(fallback, dtype=np.float64).copy()
    )
    populated = counts > 0
    means[populated] = sums[populated] / counts[populated]
    return means


def _build_dense_calibration_series(
    history: SeriesHistory, tz_name: str
) -> tuple[NDArray[np.int64], NDArray[np.float64], int]:
    if not isinstance(history, SeriesHistory):
        raise ValueError(f"history must be SeriesHistory, got {history!r}")
    require_timezone(tz_name)
    valid_count = history.valid_count
    if valid_count < MIN_CALIBRATION_VALID_POINTS:
        raise ValueError(
            f"Calibration history requires at least {MIN_CALIBRATION_VALID_POINTS} valid points, got {valid_count}"
        )
    timestamps = np.arange(history.start_utc, history.as_of_utc + INTERVAL_SECONDS, INTERVAL_SECONDS, dtype=np.int64)
    raw = np.full(timestamps.size, np.nan, dtype=np.float64)
    for pt in history.points:
        if pt.load_kw is not None:
            raw[(pt.timestamp_utc - history.start_utc) // INTERVAL_SECONDS] = pt.load_kw
    valid_mask = np.isfinite(raw)
    if not np.all(valid_mask):
        # Fill missing spans by preserving the diurnal slot mean and linearly bridging residuals.
        _, slots = _local_calendar_slots(timestamps, tz_name)
        valid_idx = np.flatnonzero(valid_mask)
        missing_idx = np.flatnonzero(~valid_mask)
        slot_means = _slot_means(raw[valid_mask], slots[valid_mask], DAILY_STEPS, fallback=float(np.mean(raw[valid_mask])))
        interp_resid = np.interp(missing_idx, valid_idx, raw[valid_idx] - slot_means[slots[valid_idx]])
        raw[missing_idx] = slot_means[slots[missing_idx]] + interp_resid
    return timestamps, raw, valid_count


def _validate_sample_inputs(
    dist: FittedSeriesDistribution,
    generator_name: str,
    *,
    start_utc: int,
    duration_seconds: int,
    seed: int,
    stress: StressConfig | None,
) -> tuple[NDArray[np.int64], np.random.Generator]:
    if not isinstance(dist, FittedSeriesDistribution):
        raise ValueError(f"dist must be FittedSeriesDistribution, got {dist!r}")
    if dist.generator_name != generator_name:
        raise ValueError(
            f"FittedSeriesDistribution was fit by {dist.generator_name!r}, expected {generator_name!r}"
        )
    validate_5m_timestamp(start_utc)
    require_aligned_span(duration_seconds, "duration_seconds", allow_zero=False)
    require_non_neg_int(seed, "seed")
    if stress is not None and not isinstance(stress, StressConfig):
        raise ValueError(f"stress must be StressConfig or None, got {stress!r}")
    timestamps = np.arange(start_utc, start_utc + duration_seconds, INTERVAL_SECONDS, dtype=np.int64)
    return timestamps, np.random.default_rng(seed)


def _build_series_data(
    dist: FittedSeriesDistribution,
    timestamps: NDArray[np.int64],
    values: NDArray[np.float64],
    baseline: NDArray[np.float64],
    stress: StressConfig | None,
    rng: np.random.Generator,
) -> InMemorySeriesData:
    if stress is not None:
        stressed, missing = apply_stress(values, baseline, stress, rng)
    else:
        stressed, missing = values, np.zeros(values.size, dtype=np.bool_)
    points = tuple(
        HistoryPoint(int(ts), None, 0) if bool(is_miss) else HistoryPoint(int(ts), float(val), 1)
        for ts, val, is_miss in zip(timestamps, stressed, missing)
    )
    return InMemorySeriesData(series=dist.series, timezone=dist.timezone, points=points)

