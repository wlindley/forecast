from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

_SECONDS_PER_DAY = 86_400
_HOURS_PER_DAY = 24
_MAD_TO_SIGMA = 1.4826
_MIN_HOUR_SAMPLES = 5
_SIGMA_FLOOR = 1e-6
_SIGMA_FLOOR_RATIO = 0.25
_XI_ZERO_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class GpdFit:
    threshold: float
    beta: float
    xi: float
    raw_xi: float
    n_exceedances: int
    clamped: bool


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz).utcoffset()
    return int(offset.total_seconds()) if offset is not None else 0


def local_hours(timestamps_utc: NDArray[np.int64], tz: ZoneInfo) -> NDArray[np.int16]:
    if timestamps_utc.size == 0:
        return np.empty(0, dtype=np.int16)
    utc_days = timestamps_utc // _SECONDS_PER_DAY
    d_min, d_max = int(utc_days.min()), int(utc_days.max())
    bound_offs = [_utc_offset_seconds(d * _SECONDS_PER_DAY, tz) for d in range(d_min, d_max + 2)]
    offsets = np.array(bound_offs[:-1], dtype=np.int64)[utc_days - d_min]
    for i in range(len(bound_offs) - 1):
        if bound_offs[i] != bound_offs[i + 1]:
            mask = utc_days == (d_min + i)
            offsets[mask] = np.array([_utc_offset_seconds(int(t), tz) for t in timestamps_utc[mask]], dtype=np.int64)
    return (((timestamps_utc + offsets) % _SECONDS_PER_DAY) // 3600).astype(np.int16)


def _mad_sigma(values: NDArray[np.float64]) -> float:
    s = np.sort(values)
    n = s.size
    mid = n // 2
    med = float(s[mid]) if (n & 1) else 0.5 * float(s[mid - 1] + s[mid])
    dev = np.sort(np.abs(s - med))
    return _MAD_TO_SIGMA * (float(dev[mid]) if (n & 1) else 0.5 * float(dev[mid - 1] + dev[mid]))


def compute_tod_sigma(
    timestamps_utc: NDArray[np.int64], residuals: NDArray[np.float64], tz: ZoneInfo
) -> NDArray[np.float64]:
    sigma_global = _mad_sigma(residuals)
    if sigma_global <= _SIGMA_FLOOR:
        std_all = float(np.std(residuals))
        if std_all <= _SIGMA_FLOOR:
            return np.ones(_HOURS_PER_DAY, dtype=np.float64)
        sigma_global = std_all
    floor = max(_SIGMA_FLOOR_RATIO * sigma_global, _SIGMA_FLOOR)
    hours = local_hours(timestamps_utc, tz)
    counts = np.bincount(hours, minlength=_HOURS_PER_DAY)
    order = np.argsort(hours, kind="mergesort")
    sorted_res = residuals[order]
    starts = np.zeros(_HOURS_PER_DAY + 1, dtype=np.intp)
    np.cumsum(counts, out=starts[1:])
    sigma = np.empty(_HOURS_PER_DAY, dtype=np.float64)
    for hour in range(_HOURS_PER_DAY):
        if counts[hour] >= _MIN_HOUR_SAMPLES:
            vals = sorted_res[starts[hour] : starts[hour + 1]]
        else:
            prev_h, next_h = (hour - 1) % _HOURS_PER_DAY, (hour + 1) % _HOURS_PER_DAY
            vals = np.concatenate((
                sorted_res[starts[prev_h] : starts[prev_h + 1]],
                sorted_res[starts[hour] : starts[hour + 1]],
                sorted_res[starts[next_h] : starts[next_h + 1]],
            ))
        sigma[hour] = max(_mad_sigma(vals), floor) if vals.size >= _MIN_HOUR_SAMPLES else max(sigma_global, floor)
    return sigma


def decluster_exceedances_with_timestamps(
    timestamps_utc: NDArray[np.int64], values: NDArray[np.float64], threshold: float, cluster_gap_seconds: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    if timestamps_utc.size != values.size:
        raise ValueError("timestamps_utc and values must have equal length")
    if timestamps_utc.size > 1 and bool(np.any(timestamps_utc[1:] < timestamps_utc[:-1])):
        order = np.argsort(timestamps_utc, kind="mergesort")
        timestamps_utc, values = timestamps_utc[order], values[order]
    above = values > threshold
    if not bool(np.any(above)):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    ex_ts = timestamps_utc[above]
    ex_vals = values[above] - threshold
    new_cluster = np.empty(ex_ts.size, dtype=np.bool_)
    new_cluster[0] = True
    new_cluster[1:] = (ex_ts[1:] - ex_ts[:-1]) > cluster_gap_seconds
    starts = np.flatnonzero(new_cluster)
    ends = np.append(starts[1:], ex_vals.size)
    peaks = np.empty(starts.size, dtype=np.float64)
    peak_ts = np.empty(starts.size, dtype=np.int64)
    for i in range(starts.size):
        s_idx, e_idx = int(starts[i]), int(ends[i])
        rel = int(np.argmax(ex_vals[s_idx:e_idx]))
        peaks[i] = ex_vals[s_idx + rel]
        peak_ts[i] = ex_ts[s_idx + rel]
    return peaks, peak_ts


def decluster_exceedances(
    timestamps_utc: NDArray[np.int64], values: NDArray[np.float64], threshold: float, cluster_gap_seconds: int
) -> NDArray[np.float64]:
    return decluster_exceedances_with_timestamps(timestamps_utc, values, threshold, cluster_gap_seconds)[0]


def fit_gpd_pwm(
    exceedances: NDArray[np.float64], threshold: float, xi_bounds: tuple[float, float] = (-0.2, 0.5)
) -> GpdFit:
    y = np.sort(np.asarray(exceedances, dtype=np.float64))
    n = y.size
    if n < 2 or not bool(np.all(np.isfinite(y))) or float(y[0]) <= 0.0:
        raise ValueError("exceedances must contain at least 2 finite positive values")
    a0 = float(np.mean(y))
    weights = np.arange(n - 1, -1, -1, dtype=np.float64) / float(n - 1)
    a1 = float(np.mean(weights * y))
    denom = a0 - 2.0 * a1
    xi_lo, xi_hi = xi_bounds
    raw_xi = float("-inf") if denom <= 1e-12 * max(a0, 1.0) else 2.0 - (a0 / denom)
    xi = min(max(raw_xi, xi_lo), xi_hi)
    beta = a0 * (1.0 - xi)
    return GpdFit(threshold=threshold, beta=beta, xi=xi, raw_xi=raw_xi, n_exceedances=n, clamped=(xi != raw_xi))


def gpd_quantile(
    fit: GpdFit,
    target_quantile: float,
    threshold_quantile: float,
    *,
    exceedance_rate: float | None = None,
) -> float:
    if exceedance_rate is None:
        if not (threshold_quantile < target_quantile < 1.0):
            raise ValueError(f"Expected {threshold_quantile} < target_quantile < 1.0, got {target_quantile}")
        rate = 1.0 - threshold_quantile
    else:
        if not (0.0 < exceedance_rate < 1.0):
            raise ValueError(f"exceedance_rate must be in (0.0, 1.0), got {exceedance_rate}")
        if not (0.0 < target_quantile < 1.0) or (1.0 - target_quantile) >= exceedance_rate:
            raise ValueError(
                f"Expected 1 - target_quantile < exceedance_rate ({exceedance_rate}), got target_quantile={target_quantile}"
            )
        rate = exceedance_rate
    ratio = (1.0 - target_quantile) / rate
    if abs(fit.xi) < _XI_ZERO_EPS:
        return fit.threshold - fit.beta * math.log(ratio)
    return fit.threshold + (fit.beta / fit.xi) * (math.pow(ratio, -fit.xi) - 1.0)


def small_sample_tail_quantile(
    z: NDArray[np.float64], threshold: float, target_quantile: float, threshold_quantile: float
) -> float:
    del threshold, threshold_quantile
    return float(np.quantile(z, target_quantile))
