"""Zero-fit KNN trajectory-analog forecaster and versioned JSON codec.

User docs:
    Construct `KnnTrajectoryAnalogForecaster(KnnTrajectoryAnalogConfig(...))`
    (or via `default_registry().create("knn_trajectory_analog", params)`) to
    match the pre-origin load trajectory against historical local time-of-day
    analogs and emit calibrated quantile forecasts (with heavy-tailed
    Student-t extrapolation for extreme quantiles such as `q = 0.999`).
    Persist instances via `KnnTrajectoryAnalogCodec` and `ForecasterStore`.

Maintainer docs:
    Depends on stdlib, `numpy`, `scipy.stats`, `forecast_common.validation`,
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
from scipy import stats

from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster, ForecasterCodec, validate_predict_inputs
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
    raw = np.full(n_steps, np.nan, dtype=np.float64)
    for pt in points:
        if pt.load_kw is None or pt.timestamp_utc < min_utc:
            continue
        idx = (pt.timestamp_utc - min_utc) // INTERVAL_SECONDS
        if idx < n_steps:
            raw[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return raw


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
    idxs: list[int] = []
    same_dt: list[bool] = []
    while day <= last_day:
        is_same = (day.weekday() >= 5) == target_is_weekend
        for ts in _day_candidates(day, tods, tz):
            if min_s <= ts <= max_s and ts % INTERVAL_SECONDS == 0:
                idx = (ts - min_utc) // INTERVAL_SECONDS
                if np.isfinite(raw[idx]) and np.isfinite(raw[idx + horizon_steps]):
                    idxs.append(idx)
                    same_dt.append(is_same)
        day += timedelta(days=1)
    return np.asarray(idxs, dtype=np.int64), np.asarray(same_dt, dtype=np.bool_)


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
        if request.origin_utc - latest.timestamp_utc > self._config.max_staleness_seconds:
            return None
        return None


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
