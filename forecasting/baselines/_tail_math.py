from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

DEFAULT_GPD_XI_MAX = 0.15
DEFAULT_GPD_PRIOR_STRENGTH = 20.0
_MAD_TO_SIGMA = 1.4826
_DEFAULT_SLOTS_PER_DAY = 288
_DEFAULT_TOD_FLOOR_RATIO = 0.25
_DEFAULT_TOD_PRIOR_STRENGTH = 6.0
_DEFAULT_TOD_MIN_SAMPLES = 5
_DEFAULT_TOD_MIN_EPS = 1e-6


def weighted_effective_sample_size(weights: NDArray[np.float64]) -> float:
    sum_w = float(np.sum(weights))
    sum_w2 = float(np.sum(weights * weights))
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        return 0.0
    return (sum_w * sum_w) / sum_w2


def weighted_linear_quantile(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    target_quantile: float,
) -> float:
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    w_sum = float(np.sum(w_sorted))
    w_norm = w_sorted / w_sum
    cdf = np.cumsum(w_norm) - 0.5 * w_norm
    return float(np.interp(target_quantile, cdf, v_sorted))


def shrink_gpd_shape(
    raw_xi: float,
    n_exceedances: int,
    xi_min: float,
    xi_max: float,
    prior_strength: float = DEFAULT_GPD_PRIOR_STRENGTH,
) -> float:
    if not math.isfinite(raw_xi):
        return xi_min if raw_xi < 0.0 else xi_max
    weight = float(n_exceedances) / (float(n_exceedances) + prior_strength)
    shrunk = raw_xi * weight
    return min(xi_max, max(xi_min, shrunk))


def _row_medians_and_counts(mat: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    sorted_m = np.sort(mat, axis=1)
    counts = np.sum(~np.isnan(sorted_m), axis=1, dtype=np.intp)
    rows = np.arange(mat.shape[0], dtype=np.intp)
    lo = np.maximum(counts - 1, 0) // 2
    hi = np.minimum(counts // 2, mat.shape[1] - 1)
    meds = np.where(counts > 0, 0.5 * (sorted_m[rows, lo] + sorted_m[rows, hi]), np.nan)
    return meds, counts


def _bucket_neighbor_grid(
    errors: NDArray[np.float64], buckets: NDArray[np.intp], n_buckets: int
) -> NDArray[np.float64]:
    counts = np.bincount(buckets, minlength=n_buckets)
    max_c = int(counts.max())
    order = np.argsort(buckets, kind="mergesort")
    bs, es = buckets[order], errors[order]
    starts = np.empty(n_buckets, dtype=np.intp)
    starts[0] = 0
    np.cumsum(counts[:-1], out=starts[1:])
    grid = np.full(n_buckets * max_c, np.nan, dtype=np.float64)
    grid[bs * max_c + (np.arange(es.size, dtype=np.intp) - starts[bs])] = es
    g2 = grid.reshape(n_buckets, max_c)
    return np.concatenate((np.roll(g2, 1, axis=0), g2, np.roll(g2, -1, axis=0)), axis=1)


def compute_smoothed_tod_sigma(
    errors: NDArray[np.float64], tod_slots: NDArray[np.intp], *, stride_steps: int,
    slots_per_day: int = _DEFAULT_SLOTS_PER_DAY, min_bucket_samples: int = _DEFAULT_TOD_MIN_SAMPLES,
    prior_strength: float = _DEFAULT_TOD_PRIOR_STRENGTH, floor_ratio: float = _DEFAULT_TOD_FLOOR_RATIO,
    min_eps: float = _DEFAULT_TOD_MIN_EPS,
) -> tuple[NDArray[np.float64], float]:
    if errors.size == 0:
        return np.ones(slots_per_day, dtype=np.float64), 0.0
    med_all = float(np.median(errors))
    sigma_global = _MAD_TO_SIGMA * float(np.median(np.abs(errors - med_all)))
    if sigma_global <= min_eps:
        std_all = float(np.std(errors))
        if std_all <= min_eps:
            return np.ones(slots_per_day, dtype=np.float64), 0.0
        sigma_global = std_all
    n_buckets = 48 if stride_steps <= 6 else 24
    width = slots_per_day // n_buckets
    neigh = _bucket_neighbor_grid(errors, tod_slots // width, n_buckets)
    nmed, ncnt = _row_medians_and_counts(neigh)
    mad, _ = _row_medians_and_counts(np.abs(neigh - nmed[:, None]))
    raw = _MAD_TO_SIGMA * mad
    shrunk = (ncnt * raw + prior_strength * sigma_global) / (ncnt + prior_strength)
    bucket_sigma = np.where(ncnt >= min_bucket_samples, shrunk, sigma_global)
    floor = max(min_eps, floor_ratio * sigma_global)
    return np.repeat(np.maximum(bucket_sigma, floor), width), sigma_global
