"""Zero-fit KNN trajectory-analog forecaster and versioned JSON codec.

User docs:
    Construct `KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig(...))`
    (or via `default_registry().create("knn_trajectory_analog", params)`) to
    match the pre-origin load trajectory against historical local time-of-day
    analogs and emit calibrated quantile forecasts (with heavy-tailed
    Student-t extrapolation for extreme quantiles such as `q = 0.999`).
    Persist instances via `KnnTrajectoryAnalogCodec` and `ForecasterStore`.

Maintainer docs:
    Depends on stdlib, `numpy`, `scipy.special`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`. Candidate
    timestamps are resolved per calendar day in `zoneinfo.ZoneInfo` (fast path
    on standard days, fold-checked round-trips on DST transition days) and
    trajectory distances are computed in vectorized `numpy` with strict zero
    lookahead (`s + effective_horizon <= context.as_of_utc`).
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy import special

from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistoryPoint, HistorySpec,
    require_aligned_span,
)

KNN_ANALOG_MODEL_NAME = "knn_trajectory_analog"
KNN_ANALOG_MODEL_VERSION = "1"
KNN_ANALOG_FORMAT_VERSION = "1"

DistanceMetric = Literal["l2", "l1"]
_MAX_TOD_WINDOW_SECONDS = 43_200


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _require_distance_metric(value: object) -> DistanceMetric:
    if value in ("l2", "l1"):
        return value
    raise ValueError(f"distance_metric must be 'l2' or 'l1', got {value!r}")


@dataclass(frozen=True)
class KnnTrajectoryAnalogConfig:
    """Validated immutable hyperparameters for `KnnTrajectoryAnalogForecaster`."""

    lookback_seconds: int = 5_184_000
    window_seconds: int = 10_800
    tod_window_seconds: int = 1_800
    k_neighbors: int = 50
    min_neighbors: int = 10
    match_day_type: bool = True
    normalize_by_active_entities: bool = True
    distance_metric: DistanceMetric = "l2"
    diff_weight: float = 1.0
    max_staleness_seconds: int = 3_600
    min_valid_fraction: float = 0.75
    max_interp_gap_steps: int = 2
    tail_threshold_quantile: float = 0.95
    tail_df: float = 4.5

    def __post_init__(self) -> None:
        self._validate_spans_and_counts()
        self._validate_weights_and_tail()

    def _validate_spans_and_counts(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        win = require_aligned_span(self.window_seconds, "window_seconds", allow_zero=False)
        if win < 2 * INTERVAL_SECONDS:
            raise ValueError(f"window_seconds must be >= {2 * INTERVAL_SECONDS}, got {win}")
        if lb <= win:
            raise ValueError(f"lookback_seconds ({lb}) must be > window_seconds ({win})")
        tod = require_aligned_span(self.tod_window_seconds, "tod_window_seconds", allow_zero=True)
        if tod > _MAX_TOD_WINDOW_SECONDS:
            raise ValueError(f"tod_window_seconds must be <= {_MAX_TOD_WINDOW_SECONDS}, got {tod}")
        require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        k_nb = require_pos_int(self.k_neighbors, "k_neighbors")
        min_nb = require_pos_int(self.min_neighbors, "min_neighbors")
        if min_nb < 3:
            raise ValueError(f"min_neighbors must be >= 3, got {min_nb}")
        if k_nb < min_nb:
            raise ValueError(f"k_neighbors ({k_nb}) must be >= min_neighbors ({min_nb})")
        require_non_neg_int(self.max_interp_gap_steps, "max_interp_gap_steps")

    def _validate_weights_and_tail(self) -> None:
        _require_bool(self.match_day_type, "match_day_type")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        _require_distance_metric(self.distance_metric)
        diff_w = require_finite_float(self.diff_weight, "diff_weight")
        if diff_w < 0.0:
            raise ValueError(f"diff_weight must be >= 0.0, got {diff_w!r}")
        min_frac = require_finite_float(self.min_valid_fraction, "min_valid_fraction")
        if not (0.0 < min_frac <= 1.0):
            raise ValueError(f"min_valid_fraction must be in (0.0, 1.0], got {min_frac!r}")
        q0 = require_finite_float(self.tail_threshold_quantile, "tail_threshold_quantile")
        if not (0.5 < q0 <= 0.99):
            raise ValueError(f"tail_threshold_quantile must be in (0.5, 0.99], got {q0!r}")
        df = require_finite_float(self.tail_df, "tail_df")
        if df <= 2.0:
            raise ValueError(f"tail_df must be > 2.0, got {df!r}")
        object.__setattr__(self, "diff_weight", diff_w)
        object.__setattr__(self, "min_valid_fraction", min_frac)
        object.__setattr__(self, "tail_threshold_quantile", q0)
        object.__setattr__(self, "tail_df", df)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> KnnTrajectoryAnalogConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        unknown = set(data) - _CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unknown KnnTrajectoryAnalogConfig parameters: {sorted(unknown)!r}")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(KnnTrajectoryAnalogConfig))


def _extract_raw_series(
    points: tuple[HistoryPoint, ...], min_utc: int, anchor_utc: int, normalize: bool,
) -> NDArray[np.float64]:
    n_steps = (anchor_utc - min_utc) // INTERVAL_SECONDS + 1
    # Fast path when points already form a contiguous 5-minute grid covering [min_utc, anchor_utc].
    if points and (points[-1].timestamp_utc - points[0].timestamp_utc) == (len(points) - 1) * INTERVAL_SECONDS:
        lo = (min_utc - points[0].timestamp_utc) // INTERVAL_SECONDS
        hi = lo + n_steps
        if 0 <= lo and hi <= len(points):
            sub = points[lo:hi]
            if normalize:
                return np.asarray([math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub], dtype=np.float64)
            return np.asarray([math.nan if p.load_kw is None else p.load_kw for p in sub], dtype=np.float64)
    buf = [math.nan] * n_steps
    for pt in points:
        if pt.load_kw is None or pt.timestamp_utc < min_utc:
            continue
        idx = (pt.timestamp_utc - min_utc) // INTERVAL_SECONDS
        if idx < n_steps:
            buf[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return np.asarray(buf, dtype=np.float64)


def _interpolate_short_gaps(values: NDArray[np.float64], max_gap: int) -> NDArray[np.float64]:
    if max_gap <= 0 or values.size < 3:
        return values.copy()
    finite = np.isfinite(values)
    if bool(finite.all()) or not bool(finite.any()):
        return values.copy()
    valid_idx = np.flatnonzero(finite)
    if valid_idx.size < 2:
        return values.copy()
    pos = np.searchsorted(valid_idx, np.arange(values.size), side="right")
    interior = (~finite) & (pos > 0) & (pos < valid_idx.size)
    if not bool(interior.any()):
        return values.copy()
    idx_int = np.flatnonzero(interior)
    left_idx, right_idx = valid_idx[pos[idx_int] - 1], valid_idx[pos[idx_int]]
    short = (right_idx - left_idx - 1) <= max_gap
    if not bool(short.any()):
        return values.copy()
    fill_idx = idx_int[short]
    l_idx, r_idx = left_idx[short], right_idx[short]
    alpha = (fill_idx - l_idx) / (r_idx - l_idx)
    out = values.copy()
    out[fill_idx] = values[l_idx] + alpha * (values[r_idx] - values[l_idx])
    return out


def _extract_query_window(
    interp: NDArray[np.float64], window_steps: int, min_valid_fraction: float,
) -> NDArray[np.float64] | None:
    start_idx = interp.size - window_steps
    if start_idx >= 0:
        v_t = interp[start_idx:]
    else:
        v_t = np.full(window_steps, np.nan, dtype=np.float64)
        v_t[-interp.size:] = interp
    if float(np.isfinite(v_t).mean()) < min_valid_fraction:
        return None
    return v_t


def _matching_tods(target_tod: int, tod_window_seconds: int) -> tuple[int, ...]:
    half_steps = tod_window_seconds // INTERVAL_SECONDS
    return tuple(sorted({(target_tod + k * INTERVAL_SECONDS) % 86_400 for k in range(-half_steps, half_steps + 1)}))


def _dst_day_candidates(day: date, tods: tuple[int, ...], tz: ZoneInfo) -> list[int]:
    found: list[int] = []
    seen: set[int] = set()
    for tod in tods:
        hh, rem = divmod(tod, 3600)
        mm, ss = divmod(rem, 60)
        for fold in (0, 1):
            dt = datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=tz, fold=fold)
            ts = int(dt.timestamp())
            if ts in seen:
                continue
            rt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(tz)
            if (rt.year, rt.month, rt.day, rt.hour, rt.minute, rt.second) == (day.year, day.month, day.day, hh, mm, ss):
                seen.add(ts)
                found.append(ts)
    return found


def _day_candidates(day: date, tods: tuple[int, ...], tz: ZoneInfo) -> list[int]:
    start_dt = datetime(day.year, day.month, day.day, 0, 0, tzinfo=tz, fold=0)
    next_day = day + timedelta(days=1)
    end_dt = datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=tz, fold=0)
    start_off = start_dt.utcoffset()
    alt_off = datetime(day.year, day.month, day.day, 0, 0, tzinfo=tz, fold=1).utcoffset()
    # Non-DST days have constant UTC offset across the whole day, avoiding per-slot ZoneInfo lookups.
    if start_off == end_dt.utcoffset() and start_off == alt_off:
        midnight_utc = int(start_dt.timestamp())
        return [midnight_utc + tod for tod in tods]
    return _dst_day_candidates(day, tods, tz)


def _find_candidate_origins(
    raw: NDArray[np.float64], min_utc: int, min_s: int, max_s: int,
    anchor_utc: int, horizon_steps: int, tod_window_seconds: int, tz: ZoneInfo,
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    if max_s < min_s:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)
    anchor_local = datetime.fromtimestamp(anchor_utc, tz=timezone.utc).astimezone(tz)
    target_tod = anchor_local.hour * 3600 + anchor_local.minute * 60 + anchor_local.second
    target_is_weekend = anchor_local.weekday() >= 5
    tods = _matching_tods(target_tod, tod_window_seconds)
    day = datetime.fromtimestamp(min_s, tz=timezone.utc).astimezone(tz).date() - timedelta(days=1)
    last_day = datetime.fromtimestamp(max_s, tz=timezone.utc).astimezone(tz).date() + timedelta(days=1)
    raw_ts: list[int] = []
    raw_same: list[bool] = []
    while day <= last_day:
        day_ts = _day_candidates(day, tods, tz)
        raw_ts.extend(day_ts)
        raw_same.extend([(day.weekday() >= 5) == target_is_weekend] * len(day_ts))
        day += timedelta(days=1)
    ts_arr = np.asarray(raw_ts, dtype=np.int64)
    same_arr = np.asarray(raw_same, dtype=np.bool_)
    in_range = (ts_arr >= min_s) & (ts_arr <= max_s) & ((ts_arr % INTERVAL_SECONDS) == 0)
    idxs = (ts_arr[in_range] - min_utc) // INTERVAL_SECONDS
    same_arr = same_arr[in_range]
    valid = np.isfinite(raw[idxs]) & np.isfinite(raw[idxs + horizon_steps])
    return idxs[valid], same_arr[valid]


def _gather_usable_pool(
    interp: NDArray[np.float64], cand_idx: NDArray[np.int64], same_day_type: NDArray[np.bool_],
    v_t: NDArray[np.float64], config: KnnTrajectoryAnalogConfig,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_], bool] | None:
    offsets = np.arange(-(v_t.size - 1), 1, dtype=np.int64)
    grid_idx = cand_idx[:, None] + offsets[None, :]
    in_bounds = grid_idx >= 0
    v_cand = np.where(in_bounds, interp[np.where(in_bounds, grid_idx, 0)], np.nan)
    lvl_mask = np.isfinite(v_cand) & np.isfinite(v_t)[None, :]
    usable = lvl_mask.mean(axis=1) >= config.min_valid_fraction
    cand_idx, same_day_type, v_cand, lvl_mask = (
        cand_idx[usable], same_day_type[usable], v_cand[usable], lvl_mask[usable],
    )
    if cand_idx.size < config.min_neighbors:
        return None
    if config.match_day_type:
        if int(same_day_type.sum()) >= config.min_neighbors:
            return cand_idx[same_day_type], v_cand[same_day_type], lvl_mask[same_day_type], False
        return cand_idx, v_cand, lvl_mask, True
    return cand_idx, v_cand, lvl_mask, False


def _masked_scaled_distance(
    cand: NDArray[np.float64], query: NDArray[np.float64], mask: NDArray[np.bool_], metric: DistanceMetric,
) -> NDArray[np.float64]:
    counts = mask.sum(axis=1)
    valid = counts > 0
    if not bool(valid.any()):
        return np.zeros(cand.shape[0], dtype=np.float64)
    err = np.where(mask, cand - query[None, :], 0.0)
    safe_counts = np.where(valid, counts, 1)
    raw = np.sqrt((err * err).sum(axis=1) / safe_counts) if metric == "l2" else np.abs(err).sum(axis=1) / safe_counts
    if not bool(valid.all()):
        # Avoid giving candidates with zero overlapping diff pairs an artificial zero-distance bonus.
        raw = np.where(valid, raw, float(np.median(raw[valid])))
    finite_vals = cand[np.isfinite(cand)]
    scale = float(np.std(finite_vals)) if finite_vals.size > 1 else 0.0
    if scale <= 1e-12:
        max_raw = float(np.max(raw))
        scale = max_raw if max_raw > 1e-12 else 1.0
    return raw / scale


def _compute_trajectory_distances(
    v_cand: NDArray[np.float64], lvl_mask: NDArray[np.bool_], v_t: NDArray[np.float64], config: KnnTrajectoryAnalogConfig,
) -> NDArray[np.float64]:
    d_lvl = _masked_scaled_distance(v_cand, v_t, lvl_mask, config.distance_metric)
    if config.diff_weight == 0.0:
        return d_lvl
    dv_cand = np.diff(v_cand, axis=1)
    dv_t = np.diff(v_t)
    diff_mask = np.isfinite(dv_cand) & np.isfinite(dv_t)[None, :]
    d_diff = _masked_scaled_distance(dv_cand, dv_t, diff_mask, config.distance_metric)
    if config.distance_metric == "l2":
        return np.sqrt(d_lvl * d_lvl + config.diff_weight * d_diff * d_diff)
    return d_lvl + config.diff_weight * d_diff


def _rbf_weights(distances: NDArray[np.float64]) -> NDArray[np.float64]:
    tau = float(np.median(distances))
    if tau <= 1e-12:
        # Exact tau -> 0+ limit: uniform weight across exact trajectory matches.
        exact = distances <= 1e-12
        return exact.astype(np.float64) / float(exact.sum())
    logits = -0.5 * (distances / tau) ** 2
    logits -= float(np.max(logits))
    raw_w = np.exp(logits)
    return raw_w / float(raw_w.sum())


def _weighted_quantile_curve(
    deltas: NDArray[np.float64], weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    order = np.argsort(deltas, kind="mergesort")
    sd, sw = deltas[order], weights[order]
    return np.cumsum(sw) - 0.5 * sw, sd


def _predict_delta_quantile(
    deltas: NDArray[np.float64], weights: NDArray[np.float64], q: float, config: KnnTrajectoryAnalogConfig,
) -> tuple[float, bool]:
    cdf, sd = _weighted_quantile_curve(deltas, weights)
    q_emp = float(np.interp(q, cdf, sd))
    q0 = config.tail_threshold_quantile
    if 1.0 - q0 <= q <= q0:
        return q_emp, False
    df = config.tail_df
    q_med = float(np.interp(0.5, cdf, sd))
    w_mean = float(np.sum(weights * deltas))
    s_std = math.sqrt(max(0.0, float(np.sum(weights * (deltas - w_mean) ** 2))) * (df - 2.0) / df)
    s_iqr = max(0.0, float(np.interp(0.75, cdf, sd)) - float(np.interp(0.25, cdf, sd))) / (
        2.0 * float(special.stdtrit(df, 0.75))
    )
    t_q0 = float(special.stdtrit(df, q0))
    # Anchor heavy-tailed Student-t at Q_emp(q0) so extreme quantiles stay monotonic and calibrated for small K.
    if q > q0:
        q_hi = float(np.interp(q0, cdf, sd))
        scale = max(max(0.0, q_hi - q_med) / t_q0, s_std, s_iqr)
        return max(q_emp, q_hi + scale * (float(special.stdtrit(df, q)) - t_q0)), True
    q_lo = float(np.interp(1.0 - q0, cdf, sd))
    scale = max(max(0.0, q_med - q_lo) / t_q0, s_std, s_iqr)
    return min(q_emp, q_lo - scale * (float(special.stdtrit(df, 1.0 - q)) - t_q0)), True


class KnnTrajectoryAnalogForecaster(Forecaster):
    """Training-free KNN trajectory-analog forecaster with heavy-tail quantiles."""

    def __init__(self, config: KnnTrajectoryAnalogConfig | None = None) -> None:
        if config is None:
            config = KnnTrajectoryAnalogConfig()
        elif not isinstance(config, KnnTrajectoryAnalogConfig):
            raise TypeError(f"config must be KnnTrajectoryAnalogConfig, got {type(config).__name__}")
        self._config = config
        # Fetch lookback + window + origin slot so the oldest analog has a complete pre-origin window.
        total_lookback = config.lookback_seconds + config.window_seconds + INTERVAL_SECONDS
        self._spec = ForecasterSpec(
            name=KNN_ANALOG_MODEL_NAME,
            version=KNN_ANALOG_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=total_lookback),
            description="Training-free KNN local-TOD trajectory-analog quantile forecaster.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> KnnTrajectoryAnalogConfig:
        return self._config

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        anchor_utc = latest.timestamp_utc
        horizon_steps = (request.horizon_seconds + staleness) // INTERVAL_SECONDS
        min_utc = max(context.target.start_utc, anchor_utc - self._config.lookback_seconds - self._config.window_seconds)
        raw = _extract_raw_series(context.target.points, min_utc, anchor_utc, self._config.normalize_by_active_entities)
        interp = _interpolate_short_gaps(raw, self._config.max_interp_gap_steps)
        v_t = _extract_query_window(interp, self._config.window_seconds // INTERVAL_SECONDS, self._config.min_valid_fraction)
        if v_t is None:
            return None
        cand_idx, same_dt = _find_candidate_origins(
            raw, min_utc, max(min_utc, anchor_utc - self._config.lookback_seconds),
            anchor_utc - horizon_steps * INTERVAL_SECONDS, anchor_utc, horizon_steps,
            self._config.tod_window_seconds, ZoneInfo(context.timezone),
        )
        pool = _gather_usable_pool(interp, cand_idx, same_dt, v_t, self._config)
        if pool is None:
            return None
        return self._score_and_build_forecast(context, request, latest, raw, v_t, horizon_steps, pool)

    def _score_and_build_forecast(
        self, context: ForecastContext, request: ForecastRequest, latest: HistoryPoint,
        raw: NDArray[np.float64], v_t: NDArray[np.float64], horizon_steps: int,
        pool: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_], bool],
    ) -> Forecast:
        cand_idx, v_cand, lvl_mask, day_type_fallback = pool
        distances = _compute_trajectory_distances(v_cand, lvl_mask, v_t, self._config)
        k = min(self._config.k_neighbors, int(cand_idx.size))
        order = np.lexsort((-cand_idx, distances))[:k]
        top_idx = cand_idx[order]
        weights = _rbf_weights(distances[order])
        deltas = raw[top_idx + horizon_steps] - raw[top_idx]
        delta_q, tail_extrap = _predict_delta_quantile(deltas, weights, request.target_quantile, self._config)
        anchor_scale = float(latest.active_entities) if self._config.normalize_by_active_entities else 1.0
        assert latest.load_kw is not None
        predicted_kw = (latest.load_kw / anchor_scale + delta_q) * anchor_scale
        eff_n = 1.0 / float(np.sum(weights * weights))
        metadata = (
            ("source_timestamp_utc", str(latest.timestamp_utc)), ("staleness_seconds", str(request.origin_utc - latest.timestamp_utc)),
            ("neighbors_used", str(k)), ("effective_neighbors", f"{eff_n:.2f}"),
            ("day_type_fallback", "1" if day_type_fallback else "0"), ("tail_extrapolated", "1" if tail_extrap else "0"),
            ("anchor_active_entities", str(latest.active_entities)),
        )
        return Forecast(
            series=context.series, origin_utc=request.origin_utc, horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile, predicted_kw=predicted_kw,
            model_name=self._spec.name, model_version=self._spec.version, metadata=metadata,
        )


class KnnTrajectoryAnalogCodec(ForecasterCodec):
    """Versioned UTF-8 JSON codec for `KnnTrajectoryAnalogForecaster` (never pickle)."""

    @property
    def model_name(self) -> str:
        return KNN_ANALOG_MODEL_NAME

    @property
    def model_version(self) -> str:
        return KNN_ANALOG_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return KNN_ANALOG_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, KnnTrajectoryAnalogForecaster):
            raise TypeError(f"Expected KnnTrajectoryAnalogForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": KNN_ANALOG_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> KnnTrajectoryAnalogForecaster:
        if manifest.format_version != KNN_ANALOG_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != KNN_ANALOG_FORMAT_VERSION:
            raise ValueError(f"Invalid KnnTrajectoryAnalogForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict) or set(raw_cfg) != _CONFIG_KEYS:
            raise ValueError(f"Invalid KnnTrajectoryAnalogConfig payload keys: {raw_cfg!r}")
        return KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig.from_dict(raw_cfg))


def _build_knn_trajectory_analog(params: Mapping[str, object]) -> Forecaster:
    return KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig.from_dict(params))


REGISTRATION = DirectForecasterRegistration(
    spec=KnnTrajectoryAnalogForecaster().spec,
    factory=_build_knn_trajectory_analog,
    codecs=(KnnTrajectoryAnalogCodec(),),
)
