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
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backtesting.specs import StressConfig
from forecast_common.validation import require_pos_int, require_timezone
from forecast_data import INTERVAL_SECONDS, validate_5m_timestamp, validate_identifier
from forecasting import InMemorySeriesData, SeriesHistory, SeriesRef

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
