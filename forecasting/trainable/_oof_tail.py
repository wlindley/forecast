from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_non_neg_int
from forecasting.baselines._evt_math import decluster_exceedances_with_timestamps, fit_gpd_pwm, local_hours
from forecasting.baselines._tail_math import compute_smoothed_tod_sigma

_XI_ZERO_EPS = 1e-6
_MIN_GPD_EXCEEDANCES = 6
_MIN_SERIES_XI_EXCEEDANCES = 15
_MAX_CLUSTER_GAP_SECONDS = 86_400
_XI_MIN = 0.0
_XI_MAX = 0.20
_PRIOR_XI = 0.08
_PRIOR_XI_STRENGTH = 12.0
_SERIES_XI_SHRINKAGE = 15.0
_SERIES_BETA_SHRINKAGE = 4.0
_TOD_MIN_NEFF = 96.0
_TOD_PRIOR_STRENGTH = 24.0
_TOD_MIN_MULT = 0.5
_TOD_MAX_MULT = 2.0
_EMPIRICAL_FLOOR_MIN_SAMPLES = 200
_HOURS_PER_DAY = 24


@dataclass(frozen=True, slots=True)
class TimeBlockedFold:

    train_idx: NDArray[np.intp]
    val_idx: NDArray[np.intp]


def _parse_optional_n_eff(raw: object) -> float | None:
    if raw is None:
        return None
    val = require_finite_float(raw, "n_eff")
    if val <= 0.0:
        raise ValueError(f"n_eff must be > 0, got {val!r}")
    return val


def _parse_optional_tod_multipliers(raw: object) -> tuple[float, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != _HOURS_PER_DAY:
        raise ValueError(f"tod_multipliers must be a sequence of {_HOURS_PER_DAY} positive floats")
    vals = tuple(require_finite_float(v, "tod_multipliers") for v in raw)
    if any(v <= 0.0 for v in vals):
        raise ValueError("tod_multipliers entries must be > 0")
    return vals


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
    n_eff: float | None = None
    tod_multipliers: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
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
        if self.n_eff is not None:
            out["n_eff"] = self.n_eff
        if self.tod_multipliers is not None:
            out["tod_multipliers"] = list(self.tod_multipliers)
        return out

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
            n_eff=_parse_optional_n_eff(data.get("n_eff")),
            tod_multipliers=_parse_optional_tod_multipliers(data.get("tod_multipliers")),
        )


@dataclass(frozen=True, slots=True)
class FamilyTailCalibration:

    prior_tail: EvtConformalTail
    family_tails: dict[str, EvtConformalTail]
    series_tails: dict[str, EvtConformalTail]


@dataclass(frozen=True, slots=True)
class _SeriesTailPrep:

    series_id: str
    tau_0: float
    q50: float
    threshold_u: float
    q95: float
    q995: float
    fallback_scale: float
    n_samples: int
    n_eff: float
    exceedances: NDArray[np.float64]
    peak_ts: NDArray[np.int64]
    tod_multipliers: tuple[float, ...] | None


def series_family(series_id: str) -> str:
    return series_id.split("/", 1)[0]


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


def cold_start_tail(fallback_scale: float = 1.0, *, n_eff: float | None = None) -> EvtConformalTail:
    sc = max(abs(fallback_scale), 1e-6)
    return EvtConformalTail(
        threshold_quantile=0.95,
        threshold_u=1.645 * sc,
        gpd_beta=0.5 * sc,
        gpd_xi=_PRIOR_XI,
        empirical_q50=0.0,
        empirical_q95=1.645 * sc,
        empirical_q995=2.576 * sc,
        fallback_scale=sc,
        n_samples=0,
        n_exceedances=0,
        n_eff=n_eff,
    )


def _capped_cluster_gap(horizon_seconds: int) -> int:
    return max(0, min(horizon_seconds, _MAX_CLUSTER_GAP_SECONDS))


def _series_n_eff(timestamps_utc: NDArray[np.int64], horizon_seconds: int) -> float:
    n = int(timestamps_utc.size)
    if n <= 1:
        return float(max(n, 1))
    ordered = np.sort(timestamps_utc)
    diffs = np.diff(ordered)
    pos = diffs[diffs > 0]
    if pos.size == 0:
        return 1.0
    dt = float(np.median(pos))
    overlap_win = float(_capped_cluster_gap(horizon_seconds))
    overlap = max(1.0, overlap_win / dt)
    return max(1.0, float(n) / overlap)


def _count_unique_storms(peak_timestamps: NDArray[np.int64]) -> int:
    if peak_timestamps.size == 0:
        return 0
    ordered = np.sort(peak_timestamps)
    count = 1
    win_start = int(ordered[0])
    for ts in ordered[1:]:
        cur = int(ts)
        if cur - win_start > _MAX_CLUSTER_GAP_SECONDS:
            count += 1
            win_start = cur
    return count


def _fit_tod_multipliers(
    scores: NDArray[np.float64], target_ts: NDArray[np.int64], tz_name: str | None, n_eff: float
) -> tuple[NDArray[np.float64], tuple[float, ...] | None]:
    if tz_name is None or n_eff < _TOD_MIN_NEFF:
        return scores, None
    hours = local_hours(target_ts, ZoneInfo(tz_name)).astype(np.intp)
    sigma_24, sigma_g = compute_smoothed_tod_sigma(
        scores, hours, stride_steps=12, slots_per_day=_HOURS_PER_DAY, prior_strength=_TOD_PRIOR_STRENGTH
    )
    if sigma_g <= 1e-6:
        return scores, None
    mults = np.clip(sigma_24 / sigma_g, _TOD_MIN_MULT, _TOD_MAX_MULT)
    loc = float(np.median(scores))
    scaled = loc + (scores - loc) / mults[hours]
    return scaled, tuple(float(v) for v in mults)


def _shrink_xi_toward_prior(raw_xi: float, eff_k: float, prior_xi: float, prior_strength: float) -> float:
    if not math.isfinite(raw_xi):
        clamped = _XI_MIN if raw_xi < 0.0 else _XI_MAX
    else:
        clamped = min(_XI_MAX, max(_XI_MIN, raw_xi))
    w = eff_k / (eff_k + prior_strength) if eff_k > 0.0 else 0.0
    return min(_XI_MAX, max(_XI_MIN, w * clamped + (1.0 - w) * prior_xi))


def _shrink_log_beta(beta_obs: float, beta_prior: float, k: float, strength: float) -> float:
    obs = max(beta_obs, 1e-12)
    prior = max(beta_prior, 1e-12)
    w = k / (k + strength) if k > 0.0 else 0.0
    return math.exp(w * math.log(obs) + (1.0 - w) * math.log(prior))


def _singleton_threshold_quantile(n_samples: int, base_q: float) -> float:
    return min(base_q, max(0.75, 1.0 - 7.0 / float(max(n_samples, 1))))


def _family_threshold_quantile(total_samples: int, base_q: float) -> float:
    if total_samples >= 320:
        return min(base_q, 0.95)
    if total_samples >= 120:
        return min(base_q, 0.90)
    return min(base_q, max(0.75, 1.0 - 12.0 / float(max(total_samples, 1))))


def _prepare_series_tail(
    series_id: str,
    scores: NDArray[np.float64],
    target_ts: NDArray[np.int64],
    *,
    horizon_seconds: int,
    tau_0: float,
    tz_name: str | None,
    use_tod_scaling: bool,
) -> _SeriesTailPrep:
    n_eff = _series_n_eff(target_ts, horizon_seconds)
    scaled, tod_mults = _fit_tod_multipliers(scores, target_ts, tz_name if use_tod_scaling else None, n_eff)
    q50 = float(np.quantile(scaled, 0.50))
    u = float(np.quantile(scaled, tau_0))
    q95 = float(np.quantile(scaled, 0.95))
    q995 = float(np.quantile(scaled, 0.995))
    mad = 1.4826 * float(np.median(np.abs(scaled - q50)))
    fallback_scale = max(mad, float(np.std(scaled)), 1e-6)
    ex, peak_ts = decluster_exceedances_with_timestamps(target_ts, scaled, u, _capped_cluster_gap(horizon_seconds))
    return _SeriesTailPrep(
        series_id, tau_0, q50, u, q95, q995, fallback_scale, int(scaled.size), n_eff, ex, peak_ts, tod_mults
    )


def _fit_singleton_tail(prep: _SeriesTailPrep) -> EvtConformalTail:
    prior_beta = 0.5 * prep.fallback_scale
    k = int(prep.exceedances.size)
    if k >= _MIN_GPD_EXCEEDANCES:
        gpd = fit_gpd_pwm(prep.exceedances, prep.threshold_u, xi_bounds=(_XI_MIN, _XI_MAX))
        xi = _shrink_xi_toward_prior(gpd.raw_xi, float(k), _PRIOR_XI, _PRIOR_XI_STRENGTH)
    else:
        xi = _PRIOR_XI
    if k > 0:
        beta_obs = max(float(np.mean(prep.exceedances)) * (1.0 - xi), 1e-6 * prep.fallback_scale)
        beta = _shrink_log_beta(beta_obs, prior_beta, float(k), _SERIES_BETA_SHRINKAGE)
    else:
        beta = prior_beta
    return EvtConformalTail(
        prep.tau_0, prep.threshold_u, beta, xi, prep.q50, prep.q95, prep.q995,
        prep.fallback_scale, prep.n_samples, k, n_eff=prep.n_eff, tod_multipliers=prep.tod_multipliers,
    )


def _fit_family_level1(preps: list[_SeriesTailPrep]) -> tuple[float, float, int, float, float]:
    pooled_ex = np.concatenate([p.exceedances for p in preps]) if preps else np.empty(0, dtype=np.float64)
    pooled_ts = np.concatenate([p.peak_ts for p in preps]) if preps else np.empty(0, dtype=np.int64)
    k_raw = int(pooled_ex.size)
    k_storm = _count_unique_storms(pooled_ts)
    fb_scale = max(float(np.median([p.fallback_scale for p in preps])), 1e-6)
    if k_raw >= _MIN_GPD_EXCEEDANCES:
        gpd = fit_gpd_pwm(pooled_ex, 0.0, xi_bounds=(_XI_MIN, _XI_MAX))
        xi_f = _shrink_xi_toward_prior(gpd.raw_xi, float(k_storm), _PRIOR_XI, _PRIOR_XI_STRENGTH)
        beta_f = max(float(np.mean(pooled_ex)) * (1.0 - xi_f), 1e-6 * fb_scale)
    else:
        xi_f = _PRIOR_XI
        beta_obs = max(float(np.mean(pooled_ex)) * (1.0 - xi_f), 1e-6 * fb_scale) if k_raw > 0 else 0.5 * fb_scale
        beta_f = _shrink_log_beta(beta_obs, 0.5 * fb_scale, float(k_storm), _SERIES_BETA_SHRINKAGE)
    rho = (float(k_storm) / float(k_raw)) if k_raw > 0 else (1.0 / float(max(len(preps), 1)))
    n_eff_f = max(1.0, rho * sum(p.n_eff for p in preps))
    return beta_f, xi_f, k_storm, fb_scale, n_eff_f


def _fit_family_member(prep: _SeriesTailPrep, beta_f: float, xi_f: float, n_eff_f: float) -> EvtConformalTail:
    k_s = int(prep.exceedances.size)
    if k_s >= _MIN_SERIES_XI_EXCEEDANCES:
        gpd_s = fit_gpd_pwm(prep.exceedances, prep.threshold_u, xi_bounds=(_XI_MIN, _XI_MAX))
        xi_s = _shrink_xi_toward_prior(gpd_s.raw_xi, float(k_s), xi_f, _SERIES_XI_SHRINKAGE)
    else:
        xi_s = xi_f
    w_b = float(k_s) / (float(k_s) + _SERIES_BETA_SHRINKAGE) if k_s > 0 else 0.0
    if k_s > 0:
        beta_hat = max(float(np.mean(prep.exceedances)) * (1.0 - xi_s), 1e-6 * prep.fallback_scale)
        beta_s = _shrink_log_beta(beta_hat, beta_f, float(k_s), _SERIES_BETA_SHRINKAGE)
    else:
        beta_s = beta_f
    n_eff_s = max(1.0, min(n_eff_f, w_b * prep.n_eff + (1.0 - w_b) * n_eff_f))
    return EvtConformalTail(
        prep.tau_0, prep.threshold_u, beta_s, xi_s, prep.q50, prep.q95, prep.q995,
        prep.fallback_scale, prep.n_samples, k_s, n_eff=n_eff_s, tod_multipliers=prep.tod_multipliers,
    )


def _fit_family_group(preps: list[_SeriesTailPrep]) -> tuple[EvtConformalTail, dict[str, EvtConformalTail]]:
    beta_f, xi_f, k_storm, fb_scale, n_eff_f = _fit_family_level1(preps)
    fam_tail = EvtConformalTail(
        preps[0].tau_0,
        float(np.median([p.threshold_u for p in preps])),
        beta_f,
        xi_f,
        float(np.median([p.q50 for p in preps])),
        float(np.median([p.q95 for p in preps])),
        float(np.median([p.q995 for p in preps])),
        fb_scale,
        sum(p.n_samples for p in preps),
        k_storm,
        n_eff=n_eff_f,
    )
    members = {p.series_id: _fit_family_member(p, beta_f, xi_f, n_eff_f) for p in preps}
    return fam_tail, members


def fit_evt_conformal_tail(
    scores: NDArray[np.float64],
    target_timestamps_utc: NDArray[np.int64],
    *,
    horizon_seconds: int,
    threshold_quantile: float = 0.95,
    timezone_name: str | None = None,
    use_tod_scaling: bool = True,
) -> EvtConformalTail:
    valid = np.isfinite(scores)
    s, ts = scores[valid], target_timestamps_utc[valid]
    if s.size < 4:
        return cold_start_tail(float(np.std(s)) if s.size >= 2 else 1.0, n_eff=1.0)
    tau_0 = _singleton_threshold_quantile(int(s.size), threshold_quantile)
    prep = _prepare_series_tail(
        "", s, ts, horizon_seconds=horizon_seconds, tau_0=tau_0, tz_name=timezone_name, use_tod_scaling=use_tod_scaling
    )
    return _fit_singleton_tail(prep)


def _group_valid_series(
    scores: NDArray[np.float64],
    target_timestamps_utc: NDArray[np.int64],
    series_ids: Sequence[str],
    min_series_samples: int,
) -> dict[str, list[tuple[str, NDArray[np.float64], NDArray[np.int64]]]]:
    by_sid: dict[str, list[int]] = {}
    for i, sid in enumerate(series_ids):
        if math.isfinite(float(scores[i])):
            by_sid.setdefault(sid, []).append(i)
    by_fam: dict[str, list[tuple[str, NDArray[np.float64], NDArray[np.int64]]]] = {}
    for sid, idxs in sorted(by_sid.items()):
        if len(idxs) < min_series_samples:
            continue
        arr_i = np.asarray(idxs, dtype=np.intp)
        by_fam.setdefault(series_family(sid), []).append((sid, scores[arr_i], target_timestamps_utc[arr_i]))
    return by_fam


def _fit_family_entry(
    items: list[tuple[str, NDArray[np.float64], NDArray[np.int64]]],
    *,
    horizon_seconds: int,
    tz_map: Mapping[str, str],
    use_tod_scaling: bool,
    threshold_quantile: float,
) -> tuple[EvtConformalTail | None, dict[str, EvtConformalTail]]:
    if len(items) == 1:
        sid, s_arr, ts_arr = items[0]
        tau_0 = _singleton_threshold_quantile(int(s_arr.size), threshold_quantile)
        prep = _prepare_series_tail(
            sid, s_arr, ts_arr, horizon_seconds=horizon_seconds, tau_0=tau_0,
            tz_name=tz_map.get(sid), use_tod_scaling=use_tod_scaling,
        )
        return None, {sid: _fit_singleton_tail(prep)}
    tau_f = _family_threshold_quantile(sum(int(s.size) for _, s, _ in items), threshold_quantile)
    preps = [
        _prepare_series_tail(
            sid, s_arr, ts_arr, horizon_seconds=horizon_seconds, tau_0=tau_f,
            tz_name=tz_map.get(sid), use_tod_scaling=use_tod_scaling,
        )
        for sid, s_arr, ts_arr in items
    ]
    return _fit_family_group(preps)


def fit_family_conformal_tails(
    scores: NDArray[np.float64],
    target_timestamps_utc: NDArray[np.int64],
    series_ids: Sequence[str],
    *,
    horizon_seconds: int,
    timezones: Mapping[str, str] | None = None,
    use_tod_scaling: bool = True,
    threshold_quantile: float = 0.95,
    min_series_samples: int = 8,
) -> FamilyTailCalibration:
    tz_map = timezones or {}
    prior_tail = cold_start_tail(1.0, n_eff=1.0)
    by_fam = _group_valid_series(scores, target_timestamps_utc, series_ids, min_series_samples)
    family_tails: dict[str, EvtConformalTail] = {}
    series_tails: dict[str, EvtConformalTail] = {}
    for fam, items in by_fam.items():
        fam_tail, member_tails = _fit_family_entry(
            items, horizon_seconds=horizon_seconds, tz_map=tz_map,
            use_tod_scaling=use_tod_scaling, threshold_quantile=threshold_quantile,
        )
        if fam_tail is not None:
            family_tails[fam] = fam_tail
        series_tails.update(member_tails)
    return FamilyTailCalibration(prior_tail=prior_tail, family_tails=family_tails, series_tails=series_tails)


def _gpd_excess(beta: float, xi: float, tail_ratio: float) -> float:
    if abs(xi) < _XI_ZERO_EPS:
        return beta * math.log(tail_ratio)
    return (beta / xi) * (tail_ratio**xi - 1.0)


def _raw_tail_quantile(tail: EvtConformalTail, target_quantile: float) -> float:
    if target_quantile <= 0.50:
        z = (target_quantile - 0.50) / 0.50
        return tail.empirical_q50 + z * tail.fallback_scale * 1.645
    if target_quantile <= tail.threshold_quantile:
        frac = (target_quantile - 0.50) / max(tail.threshold_quantile - 0.50, 1e-6)
        return tail.empirical_q50 + frac * (tail.threshold_u - tail.empirical_q50)
    base_ratio = (1.0 - tail.threshold_quantile) / max(1.0 - target_quantile, 1e-9)
    conformal = ((tail.n_eff + 1.0) / tail.n_eff) if tail.n_eff is not None else 1.0
    tail_ratio = max(base_ratio * conformal, 1.0)
    gpd_val = tail.threshold_u + _gpd_excess(tail.gpd_beta, tail.gpd_xi, tail_ratio)
    use_floor = tail.n_eff is None or tail.n_samples >= _EMPIRICAL_FLOOR_MIN_SAMPLES
    if target_quantile >= 0.995 and use_floor:
        return max(gpd_val, tail.empirical_q995)
    return gpd_val


def predict_tail_quantile(
    tail: EvtConformalTail, target_quantile: float, *, local_hour: int | None = None
) -> float:
    val = _raw_tail_quantile(tail, target_quantile)
    if tail.tod_multipliers is not None and local_hour is not None:
        mult = tail.tod_multipliers[local_hour % _HOURS_PER_DAY]
        return tail.empirical_q50 + (val - tail.empirical_q50) * mult
    return val


def select_series_tail(
    series_id: str,
    series_tails: Mapping[str, EvtConformalTail],
    fallback_tail: EvtConformalTail,
    *,
    family_tails: Mapping[str, EvtConformalTail] | None = None,
) -> EvtConformalTail:
    if series_id in series_tails:
        return series_tails[series_id]
    if family_tails is not None:
        fam = series_family(series_id)
        if fam in family_tails:
            return family_tails[fam]
    return fallback_tail


def serialize_series_tails(series_tails: Mapping[str, EvtConformalTail]) -> dict[str, dict[str, object]]:
    return {sid: tail.to_dict() for sid, tail in sorted(series_tails.items())}


def deserialize_series_tails(raw: object) -> dict[str, EvtConformalTail]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"series_tails must be a mapping, got {type(raw).__name__}")
    return {str(k): EvtConformalTail.from_dict(v) for k, v in raw.items()}


def encode_versioned_json(payload: Mapping[str, object], format_version: str) -> bytes:
    return json.dumps({"format_version": format_version, **payload}, sort_keys=True).encode("utf-8")


def decode_versioned_json(
    payload: bytes, manifest_format_version: str, expected_version: str, model_label: str
) -> dict[str, object]:
    if manifest_format_version != expected_version:
        raise ValueError(
            f"{model_label} format mismatch: expected {expected_version!r}, got {manifest_format_version!r}"
        )
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {model_label} payload")
    if data.get("format_version") != expected_version:
        raise ValueError(
            f"{model_label} envelope format_version mismatch: expected {expected_version!r}, got {data.get('format_version')!r}"
        )
    return data


def decode_v1_json(payload: bytes, manifest_format_version: str, model_label: str) -> dict[str, object]:
    if manifest_format_version != "1":
        raise ValueError(f"{model_label} v1 format mismatch: got {manifest_format_version!r}")
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {model_label} payload")
    if "format_version" in data and data["format_version"] != "1":
        raise ValueError(f"{model_label} v1 envelope mismatch: got {data['format_version']!r}")
    return data
