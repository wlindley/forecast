from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

DEFAULT_GPD_XI_MAX = 0.15
DEFAULT_GPD_PRIOR_STRENGTH = 20.0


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
