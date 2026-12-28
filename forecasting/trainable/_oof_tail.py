from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_non_neg_int
from forecasting.baselines._evt_math import decluster_exceedances, fit_gpd_pwm
from forecasting.baselines._tail_math import DEFAULT_GPD_PRIOR_STRENGTH, DEFAULT_GPD_XI_MAX, shrink_gpd_shape

_XI_ZERO_EPS = 1e-6
_MIN_GPD_EXCEEDANCES = 6


@dataclass(frozen=True, slots=True)
class TimeBlockedFold:

    train_idx: NDArray[np.intp]
    val_idx: NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class EvtConformalTail:

    threshold_quantile: float
    threshold_u: float
    gpd_beta: float
    gpd_xi: float
    empirical_q50: float
    empirical_q95: float
    empirical_q995: float
    fallback_scale: float
    n_samples: int
    n_exceedances: int

    def to_dict(self) -> dict[str, object]:
        return {
            "threshold_quantile": self.threshold_quantile,
            "threshold_u": self.threshold_u,
            "gpd_beta": self.gpd_beta,
            "gpd_xi": self.gpd_xi,
            "empirical_q50": self.empirical_q50,
            "empirical_q95": self.empirical_q95,
            "empirical_q995": self.empirical_q995,
            "fallback_scale": self.fallback_scale,
            "n_samples": self.n_samples,
            "n_exceedances": self.n_exceedances,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> EvtConformalTail:
        return cls(
            threshold_quantile=require_finite_float(data["threshold_quantile"], "threshold_quantile"),
            threshold_u=require_finite_float(data["threshold_u"], "threshold_u"),
            gpd_beta=require_finite_float(data["gpd_beta"], "gpd_beta"),
            gpd_xi=require_finite_float(data["gpd_xi"], "gpd_xi"),
            empirical_q50=require_finite_float(data["empirical_q50"], "empirical_q50"),
            empirical_q95=require_finite_float(data["empirical_q95"], "empirical_q95"),
            empirical_q995=require_finite_float(data["empirical_q995"], "empirical_q995"),
            fallback_scale=require_finite_float(data["fallback_scale"], "fallback_scale"),
            n_samples=require_non_neg_int(data["n_samples"], "n_samples"),
            n_exceedances=require_non_neg_int(data["n_exceedances"], "n_exceedances"),
        )


def make_time_blocked_folds(
    timestamps_utc: NDArray[np.int64], n_folds: int, embargo_seconds: int
) -> tuple[TimeBlockedFold, ...]:
    if timestamps_utc.size == 0 or n_folds < 1:
        return ()
    uniq_ts = np.unique(timestamps_utc)
    if uniq_ts.size < n_folds + 1:
        return ()
    edges = np.linspace(0, uniq_ts.size, n_folds + 2, dtype=np.intp)
    folds: list[TimeBlockedFold] = []
    for f in range(n_folds):
        val_lo = int(uniq_ts[edges[f + 1]])
        val_hi = int(uniq_ts[edges[f + 2] - 1])
        train_cut = val_lo - embargo_seconds
        tr_idx = np.flatnonzero(timestamps_utc <= train_cut)
        va_idx = np.flatnonzero((timestamps_utc >= val_lo) & (timestamps_utc <= val_hi))
        if tr_idx.size > 0 and va_idx.size > 0:
            folds.append(TimeBlockedFold(train_idx=tr_idx, val_idx=va_idx))
    return tuple(folds)


def cold_start_tail(fallback_scale: float = 1.0) -> EvtConformalTail:
    sc = max(abs(fallback_scale), 1e-6)
    return EvtConformalTail(
        threshold_quantile=0.95,
        threshold_u=1.645 * sc,
        gpd_beta=0.5 * sc,
        gpd_xi=0.0,
        empirical_q50=0.0,
        empirical_q95=1.645 * sc,
        empirical_q995=2.576 * sc,
        fallback_scale=sc,
        n_samples=0,
        n_exceedances=0,
    )


def _fit_gpd_params(
    ex: NDArray[np.float64], q95: float, fallback_scale: float,
    xi_min: float, xi_max: float, prior_strength: float,
) -> tuple[float, float, int]:
    if ex.size >= _MIN_GPD_EXCEEDANCES:
        gpd = fit_gpd_pwm(ex, q95, xi_bounds=(xi_min, xi_max))
        shrunk_xi = shrink_gpd_shape(gpd.raw_xi, gpd.n_exceedances, xi_min, xi_max, prior_strength)
        return max(gpd.beta, 1e-6 * fallback_scale), shrunk_xi, gpd.n_exceedances
    beta_fb = max(float(np.mean(ex)) if ex.size > 0 else 0.5 * fallback_scale, 1e-6)
    return beta_fb, 0.0, int(ex.size)


def fit_evt_conformal_tail(
    scores: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    *,
    cluster_gap_seconds: int,
    threshold_quantile: float = 0.95,
    xi_min: float = -0.2,
    xi_max: float = DEFAULT_GPD_XI_MAX,
    prior_strength: float = DEFAULT_GPD_PRIOR_STRENGTH,
) -> EvtConformalTail:
    valid = np.isfinite(scores)
    s, ts = scores[valid], timestamps_utc[valid]
    if s.size < 4:
        return cold_start_tail(float(np.std(s)) if s.size >= 2 else 1.0)
    q50, q95, q995 = float(np.quantile(s, 0.50)), float(np.quantile(s, threshold_quantile)), float(np.quantile(s, 0.995))
    mad = 1.4826 * float(np.median(np.abs(s - q50)))
    fallback_scale = max(mad, float(np.std(s)), 1e-6)
    ex = decluster_exceedances(ts, s, q95, max(cluster_gap_seconds, 0))
    beta, xi, n_ex = _fit_gpd_params(ex, q95, fallback_scale, xi_min, xi_max, prior_strength)
    return EvtConformalTail(
        threshold_quantile, q95, beta, xi, q50, q95, q995, fallback_scale, int(s.size), n_ex
    )


def _gpd_excess(beta: float, xi: float, tail_ratio: float) -> float:
    if abs(xi) < _XI_ZERO_EPS:
        return beta * math.log(tail_ratio)
    return (beta / xi) * (tail_ratio**xi - 1.0)


def predict_tail_quantile(tail: EvtConformalTail, target_quantile: float) -> float:
    if target_quantile <= 0.50:
        z = (target_quantile - 0.50) / 0.50
        return tail.empirical_q50 + z * tail.fallback_scale * 1.645
    if target_quantile <= tail.threshold_quantile:
        frac = (target_quantile - 0.50) / max(tail.threshold_quantile - 0.50, 1e-6)
        return tail.empirical_q50 + frac * (tail.threshold_u - tail.empirical_q50)
    tail_ratio = max((1.0 - tail.threshold_quantile) / max(1.0 - target_quantile, 1e-9), 1.0)
    gpd_val = tail.threshold_u + _gpd_excess(tail.gpd_beta, tail.gpd_xi, tail_ratio)
    if target_quantile >= 0.995:
        return max(gpd_val, tail.empirical_q995)
    return gpd_val


def fit_per_series_tails(
    scores: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    series_ids: tuple[str, ...] | list[str],
    *,
    cluster_gap_seconds: int,
    min_series_samples: int = 16,
    threshold_quantile: float = 0.95,
) -> tuple[EvtConformalTail, dict[str, EvtConformalTail]]:
    global_tail = fit_evt_conformal_tail(
        scores, timestamps_utc, cluster_gap_seconds=cluster_gap_seconds, threshold_quantile=threshold_quantile
    )
    by_sid: dict[str, list[int]] = {}
    for i, sid in enumerate(series_ids):
        by_sid.setdefault(sid, []).append(i)
    per_series: dict[str, EvtConformalTail] = {}
    for sid, idxs in by_sid.items():
        if len(idxs) < min_series_samples:
            continue
        arr_i = np.asarray(idxs, dtype=np.intp)
        per_series[sid] = fit_evt_conformal_tail(
            scores[arr_i], timestamps_utc[arr_i],
            cluster_gap_seconds=cluster_gap_seconds, threshold_quantile=threshold_quantile,
        )
    return global_tail, per_series


def select_series_tail(
    series_id: str, series_tails: Mapping[str, EvtConformalTail], global_tail: EvtConformalTail
) -> EvtConformalTail:
    return series_tails.get(series_id, global_tail)


def serialize_series_tails(series_tails: Mapping[str, EvtConformalTail]) -> dict[str, dict[str, object]]:
    return {sid: tail.to_dict() for sid, tail in sorted(series_tails.items())}


def deserialize_series_tails(raw: object) -> dict[str, EvtConformalTail]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"series_tails must be a mapping, got {type(raw).__name__}")
    return {str(k): EvtConformalTail.from_dict(v) for k, v in raw.items()}
