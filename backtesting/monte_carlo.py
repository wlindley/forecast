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
import math
from typing import Any
from zoneinfo import ZoneInfo

from arch.bootstrap import StationaryBootstrap, optimal_block_length
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.signal import lfilter
from statsmodels.regression.linear_model import yule_walker
from statsmodels.tsa.seasonal import MSTL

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
_STL_JUMP = 24
_AR_BURN_IN = 256
_COPULA_BUCKETS = 2 * DAILY_STEPS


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


@dataclass(frozen=True)
class _MstlBootstrapState:
    daily_baseline: tuple[float, ...]
    weekly_baseline: tuple[float, ...] | None
    residuals: tuple[float, ...]
    block_length: int


def _decompose_mstl_trend(dense: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
    # statsmodels MSTL requires nobs > 2 * period; seasonal_deg=0 avoids overfitting 2-week spans.
    stl_kwargs: dict[str, int | bool | None] = {
        "seasonal_deg": 0,
        "seasonal_jump": _STL_JUMP,
        "trend_jump": _STL_JUMP,
        "low_pass_jump": _STL_JUMP,
    }
    if dense.size > 2 * WEEKLY_STEPS:
        res = MSTL(dense, periods=(DAILY_STEPS, WEEKLY_STEPS), iterate=2, stl_kwargs=stl_kwargs).fit()
        return np.asarray(res.trend, dtype=np.float64), True
    if dense.size > 2 * DAILY_STEPS:
        res = MSTL(dense, periods=(DAILY_STEPS,), iterate=2, stl_kwargs=stl_kwargs).fit()
        return np.asarray(res.trend, dtype=np.float64), dense.size >= 2 * WEEKLY_STEPS
    return np.full(dense.size, float(np.mean(dense)), dtype=np.float64), False


def _compute_optimal_block_length(residuals: NDArray[np.float64], min_block: int, max_block: int) -> int:
    if float(np.std(residuals)) <= 1e-12:
        return min_block
    opt = optimal_block_length(residuals)
    raw = float(opt["stationary"].iloc[0])
    if not math.isfinite(raw):
        return min_block
    return max(min_block, min(max_block, int(round(raw))))


def _fit_mstl_baselines(
    detrended: NDArray[np.float64],
    level: float,
    weekdays: NDArray[np.int64],
    slots: NDArray[np.int64],
    has_weekly: bool,
) -> tuple[tuple[float, ...], tuple[float, ...] | None, NDArray[np.float64]]:
    daily_seas = _slot_means(detrended, slots, DAILY_STEPS, fallback=0.0)
    daily_baseline = tuple(float(v) for v in (level + daily_seas))
    if not has_weekly:
        return daily_baseline, None, detrended - daily_seas[slots]
    weekly_slots = weekdays * DAILY_STEPS + slots
    weekly_seas = _slot_means(detrended, weekly_slots, WEEKLY_STEPS, fallback=np.tile(daily_seas, 7))
    weekly_baseline = tuple(float(v) for v in (level + weekly_seas))
    return daily_baseline, weekly_baseline, detrended - weekly_seas[weekly_slots]


class MstlBlockBootstrapGenerator(SyntheticSeriesGenerator):
    """MSTL seasonal decomposition paired with Politis-White stationary block bootstrap."""

    def __init__(self, *, min_block_length: int = MIN_BLOCK_LENGTH, max_block_length: int = MAX_BLOCK_LENGTH) -> None:
        self._min_block = require_pos_int(min_block_length, "min_block_length")
        self._max_block = require_pos_int(max_block_length, "max_block_length")
        if self._min_block > self._max_block:
            raise ValueError(f"min_block_length ({self._min_block}) must be <= max_block_length ({self._max_block})")

    @property
    def name(self) -> str:
        return "mstl_block_bootstrap"

    def fit(self, history: SeriesHistory, timezone: str) -> FittedSeriesDistribution:
        timestamps, dense, valid_count = _build_dense_calibration_series(history, timezone)
        weekdays, slots = _local_calendar_slots(timestamps, timezone)
        trend, has_weekly = _decompose_mstl_trend(dense)
        daily_base, weekly_base, residuals = _fit_mstl_baselines(
            dense - trend, float(np.mean(trend)), weekdays, slots, has_weekly
        )
        block_length = _compute_optimal_block_length(residuals, self._min_block, self._max_block)
        state = _MstlBootstrapState(
            daily_baseline=daily_base,
            weekly_baseline=weekly_base,
            residuals=tuple(float(v) for v in residuals),
            block_length=block_length,
        )
        return FittedSeriesDistribution(
            series=history.series,
            timezone=timezone,
            generator_name=self.name,
            calibration_start_utc=history.start_utc,
            calibration_as_of_utc=history.as_of_utc,
            valid_point_count=valid_count,
            state=state,
        )

    def sample(
        self,
        dist: FittedSeriesDistribution,
        *,
        start_utc: int,
        duration_seconds: int,
        seed: int,
        stress: StressConfig | None = None,
    ) -> InMemorySeriesData:
        timestamps, rng = _validate_sample_inputs(
            dist, self.name, start_utc=start_utc, duration_seconds=duration_seconds, seed=seed, stress=stress
        )
        if not isinstance(dist.state, _MstlBootstrapState):
            raise ValueError(f"Invalid fitted state for {self.name!r}: {type(dist.state).__name__}")
        weekdays, slots = _local_calendar_slots(timestamps, dist.timezone)
        if dist.state.weekly_baseline is not None:
            baseline = np.asarray(dist.state.weekly_baseline, dtype=np.float64)[weekdays * DAILY_STEPS + slots]
        else:
            baseline = np.asarray(dist.state.daily_baseline, dtype=np.float64)[slots]
        resid_arr = np.asarray(dist.state.residuals, dtype=np.float64)
        n_steps = int(timestamps.size)
        n_draws = math.ceil(n_steps / int(resid_arr.size))
        bs = StationaryBootstrap(dist.state.block_length, resid_arr, seed=rng)
        sampled_resid = np.concatenate([np.asarray(pos[0], dtype=np.float64) for pos, _ in bs.bootstrap(n_draws)])[:n_steps]
        return _build_series_data(dist, timestamps, baseline + sampled_resid, baseline, stress, rng)


@dataclass(frozen=True)
class _EmpiricalCopulaState:
    marginals: tuple[tuple[float, ...], ...]
    baseline_means: tuple[float, ...]
    ar_coeffs: tuple[float, ...]
    innovation_std: float


def _is_stationary_ar(coeffs: NDArray[np.float64]) -> bool:
    if coeffs.size == 0 or not np.all(np.isfinite(coeffs)):
        return False
    p = int(coeffs.size)
    companion = np.zeros((p, p), dtype=np.float64)
    companion[0, :] = coeffs
    if p > 1:
        companion[1:, :-1] = np.eye(p - 1, dtype=np.float64)
    return bool(float(np.max(np.abs(np.linalg.eigvals(companion)))) < 0.99)


def _fit_stationary_ar(scores: NDArray[np.float64], order: int) -> tuple[tuple[float, ...], float]:
    z_std = float(np.std(scores))
    if scores.size <= order + 1 or z_std <= 1e-12:
        return (), 1.0
    try:
        rho_raw, sigma_raw = yule_walker(scores, order=order, method="mle", demean=True, result_object=False)
        rho = np.asarray(rho_raw, dtype=np.float64)
        sigma = float(sigma_raw)
        if _is_stationary_ar(rho) and math.isfinite(sigma) and sigma > 0.0:
            # Rescale innovations so the latent Gaussian copula process has unit stationary variance.
            return tuple(float(c) for c in rho), sigma / z_std
    except (np.linalg.LinAlgError, ValueError):
        pass
    phi1 = float(np.corrcoef(scores[:-1], scores[1:])[0, 1])
    if math.isfinite(phi1) and abs(phi1) > 1e-6:
        clamped = max(-0.95, min(0.95, phi1))
        return (clamped,), math.sqrt(1.0 - clamped * clamped)
    return (), 1.0


def _build_copula_buckets(
    dense: NDArray[np.float64], weekdays: NDArray[np.int64], slots: NDArray[np.int64]
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...], NDArray[np.float64]]:
    buckets = (weekdays >= 5).astype(np.int64) * DAILY_STEPS + slots
    uniforms = np.full(dense.size, 0.5, dtype=np.float64)
    daily_pool: list[list[float]] = [[] for _ in range(DAILY_STEPS)]
    bucket_vals: list[list[float]] = [[] for _ in range(_COPULA_BUCKETS)]
    for i, b in enumerate(buckets):
        val = float(dense[i])
        bucket_vals[int(b)].append(val)
        daily_pool[int(slots[i])].append(val)
    for b in range(_COPULA_BUCKETS):
        idx = np.flatnonzero(buckets == b)
        if idx.size > 0:
            uniforms[idx] = stats.rankdata(dense[idx], method="average") / (idx.size + 1.0)
    scores = np.asarray(stats.norm.ppf(uniforms), dtype=np.float64)
    fallback_all = sorted(float(v) for v in dense)
    marginals: list[tuple[float, ...]] = []
    means: list[float] = []
    for b in range(_COPULA_BUCKETS):
        raw_vals = bucket_vals[b] or daily_pool[b % DAILY_STEPS] or fallback_all
        sorted_vals = tuple(sorted(raw_vals))
        marginals.append(sorted_vals)
        means.append(float(np.mean(sorted_vals)))
    return tuple(marginals), tuple(means), scores


def _simulate_ar_scores(
    ar_coeffs: tuple[float, ...], innovation_std: float, n_steps: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    if not ar_coeffs:
        return np.asarray(rng.normal(0.0, 1.0, size=n_steps), dtype=np.float64)
    innov = rng.normal(0.0, innovation_std, size=_AR_BURN_IN + n_steps)
    denom = np.concatenate(([1.0], -np.asarray(ar_coeffs, dtype=np.float64)))
    return np.asarray(lfilter([1.0], denom, innov), dtype=np.float64)[_AR_BURN_IN:]


class EmpiricalCopulaGenerator(SyntheticSeriesGenerator):
    """Gaussian-copula AR(p) generator with empirical `(is_weekend, slot_of_day)` marginals."""

    def __init__(self, *, ar_order: int = DEFAULT_AR_ORDER) -> None:
        self._ar_order = require_pos_int(ar_order, "ar_order")

    @property
    def name(self) -> str:
        return "empirical_copula"

    def fit(self, history: SeriesHistory, timezone: str) -> FittedSeriesDistribution:
        timestamps, dense, valid_count = _build_dense_calibration_series(history, timezone)
        weekdays, slots = _local_calendar_slots(timestamps, timezone)
        marginals, baseline_means, scores = _build_copula_buckets(dense, weekdays, slots)
        ar_coeffs, innovation_std = _fit_stationary_ar(scores, self._ar_order)
        state = _EmpiricalCopulaState(
            marginals=marginals,
            baseline_means=baseline_means,
            ar_coeffs=ar_coeffs,
            innovation_std=innovation_std,
        )
        return FittedSeriesDistribution(
            series=history.series,
            timezone=timezone,
            generator_name=self.name,
            calibration_start_utc=history.start_utc,
            calibration_as_of_utc=history.as_of_utc,
            valid_point_count=valid_count,
            state=state,
        )

    def sample(
        self,
        dist: FittedSeriesDistribution,
        *,
        start_utc: int,
        duration_seconds: int,
        seed: int,
        stress: StressConfig | None = None,
    ) -> InMemorySeriesData:
        timestamps, rng = _validate_sample_inputs(
            dist, self.name, start_utc=start_utc, duration_seconds=duration_seconds, seed=seed, stress=stress
        )
        if not isinstance(dist.state, _EmpiricalCopulaState):
            raise ValueError(f"Invalid fitted state for {self.name!r}: {type(dist.state).__name__}")
        weekdays, slots = _local_calendar_slots(timestamps, dist.timezone)
        buckets = (weekdays >= 5).astype(np.int64) * DAILY_STEPS + slots
        z_sim = _simulate_ar_scores(dist.state.ar_coeffs, dist.state.innovation_std, int(timestamps.size), rng)
        u_sim = np.asarray(stats.norm.cdf(z_sim), dtype=np.float64)
        values = np.empty(timestamps.size, dtype=np.float64)
        for b in np.unique(buckets):
            idx = np.flatnonzero(buckets == b)
            sorted_vals = dist.state.marginals[int(b)]
            if len(sorted_vals) == 1:
                values[idx] = sorted_vals[0]
            else:
                values[idx] = np.interp(u_sim[idx], np.linspace(0.0, 1.0, len(sorted_vals)), sorted_vals)
        baseline = np.asarray(dist.state.baseline_means, dtype=np.float64)[buckets]
        return _build_series_data(dist, timestamps, values, baseline, stress, rng)


class SyntheticGeneratorRegistry:
    """Ordered registry mapping generator slugs to `SyntheticSeriesGenerator` instances."""

    def __init__(self) -> None:
        self._generators: dict[str, SyntheticSeriesGenerator] = {}

    def register(self, generator: SyntheticSeriesGenerator) -> None:
        if not isinstance(generator, SyntheticSeriesGenerator):
            raise TypeError(f"generator must be SyntheticSeriesGenerator, got {type(generator).__name__}")
        name = validate_identifier(generator.name, "generator.name")
        if name in self._generators:
            raise ValueError(f"Duplicate synthetic generator registration: {name!r}")
        self._generators[name] = generator

    def get(self, name: str) -> SyntheticSeriesGenerator:
        if name not in self._generators:
            raise KeyError(f"Unknown synthetic generator: {name!r}")
        return self._generators[name]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._generators)


def default_generator_registry() -> SyntheticGeneratorRegistry:
    """Build the default registry with built-in MSTL bootstrap and empirical copula generators."""
    registry = SyntheticGeneratorRegistry()
    registry.register(MstlBlockBootstrapGenerator())
    registry.register(EmpiricalCopulaGenerator())
    return registry
