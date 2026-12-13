from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    SeriesHistory,
    require_aligned_span,
)

FIXED_KALMAN_SEASONAL_MODEL_NAME = "fixed_kalman_seasonal"
FIXED_KALMAN_SEASONAL_MODEL_VERSION = "1"
FIXED_KALMAN_SEASONAL_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_TOTAL_BUCKETS = 2 * _SLOTS_PER_DAY
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_MIN_BUCKET_SAMPLES = 3
_MAD_SCALE = 1.4826
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SIGMA_EPS = 1e-9
_BLOCK_SIZE = 24
_SS_TOL = 1e-10
_MIN_GPD_EXCEEDANCES = 8
_MIN_GPD_FIT_COUNT = 5
_MIN_GPD_XI = -0.25
_MAX_GPD_XI = 0.30


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


@dataclass(frozen=True)
class FixedKalmanSeasonalConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 14_400
    phi: float = 0.90
    level_snr: float = 0.25
    slope_snr: float = 0.02
    burn_in_seconds: int = 3_600
    innovation_stride_seconds: int = 1_800
    min_calibration_samples: int = 12
    tail_threshold_quantile: float = 0.90
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        self._validate_spans()
        self._validate_filter_and_tail()

    def _validate_spans(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        burn = require_aligned_span(self.burn_in_seconds, "burn_in_seconds", allow_zero=True)
        require_aligned_span(self.innovation_stride_seconds, "innovation_stride_seconds", allow_zero=False)
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        if burn >= lb:
            raise ValueError(f"burn_in_seconds ({burn}) must be < lookback_seconds ({lb})")
        min_cal = require_pos_int(self.min_calibration_samples, "min_calibration_samples")
        if min_cal < 3:
            raise ValueError(f"min_calibration_samples must be >= 3, got {min_cal}")

    def _validate_filter_and_tail(self) -> None:
        phi_val = require_finite_float(self.phi, "phi")
        if not (0.0 <= phi_val < 1.0):
            raise ValueError(f"phi must be in [0.0, 1.0), got {phi_val!r}")
        lvl = require_finite_float(self.level_snr, "level_snr")
        if lvl <= 0.0:
            raise ValueError(f"level_snr must be > 0.0, got {lvl!r}")
        slp = require_finite_float(self.slope_snr, "slope_snr")
        if slp < 0.0:
            raise ValueError(f"slope_snr must be >= 0.0, got {slp!r}")
        tq = require_finite_float(self.tail_threshold_quantile, "tail_threshold_quantile")
        if not (0.5 < tq < 0.99):
            raise ValueError(f"tail_threshold_quantile must be in (0.5, 0.99), got {tq!r}")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        object.__setattr__(self, "phi", phi_val)
        object.__setattr__(self, "level_snr", lvl)
        object.__setattr__(self, "slope_snr", slp)
        object.__setattr__(self, "tail_threshold_quantile", tq)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FixedKalmanSeasonalConfig:
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid FixedKalmanSeasonalConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FixedKalmanSeasonalConfig))


@dataclass(frozen=True, slots=True)
class _BucketStats:

    counts: NDArray[np.intp]
    lo_val: NDArray[np.float64]
    hi_val: NDArray[np.float64]
    prev_val: NDArray[np.float64]
    next_val: NDArray[np.float64]
    medians: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _SeasonalProfile:

    profile: NDArray[np.float64]
    bucket_stats: _BucketStats
    tod_stats: _BucketStats | None
    global_median: float


def _utc_offset_seconds(ts: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts + _utc_offset_seconds(ts, tz)
    tod_slot = (local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS
    day_type = 1 if ((local_sec // _SECONDS_PER_DAY) + 3) % 7 >= 5 else 0
    return day_type * _SLOTS_PER_DAY + tod_slot, tod_slot


def _local_slots_grid(start_utc: int, n_steps: int, tz: ZoneInfo) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    offsets = np.empty(n_steps, dtype=np.int64)
    anchor_step = _DST_ANCHOR_SECONDS // INTERVAL_SECONDS
    pos, prev_off = 0, _utc_offset_seconds(start_utc, tz)
    while pos < n_steps:
        nxt = min(pos + anchor_step, n_steps - 1)
        nxt_off = prev_off if nxt == pos else _utc_offset_seconds(start_utc + nxt * INTERVAL_SECONDS, tz)
        if nxt_off == prev_off:
            offsets[pos : nxt + 1] = prev_off
        else:
            lo, hi = pos, nxt
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _utc_offset_seconds(start_utc + mid * INTERVAL_SECONDS, tz) == prev_off:
                    lo = mid
                else:
                    hi = mid
            offsets[pos:hi], offsets[hi : nxt + 1] = prev_off, nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    local_sec = start_utc + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    tod_slots = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    day_types = ((local_day + 3) % 7 >= 5).astype(np.intp)
    return day_types * _SLOTS_PER_DAY + tod_slots, tod_slots


def _extract_dense_window(
    history: SeriesHistory, as_of_utc: int, lookback_seconds: int, normalize: bool
) -> tuple[int, NDArray[np.float64]]:
    win_start = max(history.start_utc, as_of_utc + INTERVAL_SECONDS - lookback_seconds)
    n_steps = (as_of_utc - win_start) // INTERVAL_SECONDS + 1
    pts = history.points
    if (
        len(pts) >= n_steps
        and pts[0].timestamp_utc <= win_start
        and (pts[-1].timestamp_utc - pts[0].timestamp_utc) == (len(pts) - 1) * INTERVAL_SECONDS
    ):
        lo = (win_start - pts[0].timestamp_utc) // INTERVAL_SECONDS
        if 0 <= lo and lo + n_steps <= len(pts):
            sub = pts[lo : lo + n_steps]
            gen = (
                (math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub)
                if normalize
                else (math.nan if p.load_kw is None else p.load_kw for p in sub)
            )
            return win_start, np.fromiter(gen, dtype=np.float64, count=n_steps)
    values = np.full(n_steps, np.nan, dtype=np.float64)
    for pt in pts:
        if pt.load_kw is not None and win_start <= pt.timestamp_utc <= as_of_utc:
            values[(pt.timestamp_utc - win_start) // INTERVAL_SECONDS] = (
                pt.load_kw / pt.active_entities if normalize else pt.load_kw
            )
    return win_start, values


def _compute_bucket_stats(keys: NDArray[np.intp], values: NDArray[np.float64], n_buckets: int) -> _BucketStats:
    valid = np.isfinite(values)
    k, v = (keys, values) if bool(np.all(valid)) else (keys[valid], values[valid])
    counts = np.bincount(k, minlength=n_buckets).astype(np.intp, copy=False)
    lo_val = np.full(n_buckets, np.nan, dtype=np.float64)
    hi_val = np.full(n_buckets, np.nan, dtype=np.float64)
    prev_val = np.full(n_buckets, np.nan, dtype=np.float64)
    next_val = np.full(n_buckets, np.nan, dtype=np.float64)
    if k.size > 0:
        order = np.argsort(k.astype(np.uint16), kind="stable")
        ks, vs = k[order], v[order]
        starts = np.empty(n_buckets, dtype=np.intp)
        starts[0] = 0
        np.cumsum(counts[:-1], out=starts[1:])
        max_c = int(counts.max())
        grid = np.full(n_buckets * max_c, np.inf, dtype=np.float64)
        grid[ks * max_c + (np.arange(k.size, dtype=np.intp) - starts[ks])] = vs
        g2 = grid.reshape(n_buckets, max_c)
        g2.sort(axis=1)
        rows = np.flatnonzero(counts > 0)
        c_nz = counts[rows]
        mid = c_nz // 2
        lo_val[rows], hi_val[rows] = g2[rows, (c_nz - 1) // 2], g2[rows, mid]
        prev_val[rows], next_val[rows] = g2[rows, np.maximum(0, mid - 1)], g2[rows, np.minimum(c_nz - 1, mid + 1)]
    return _BucketStats(counts, lo_val, hi_val, prev_val, next_val, 0.5 * (lo_val + hi_val))


def _build_seasonal_profile(
    buckets: NDArray[np.intp], tod_slots: NDArray[np.intp], values: NDArray[np.float64]
) -> _SeasonalProfile:
    bucket_stats = _compute_bucket_stats(buckets, values, _TOTAL_BUCKETS)
    if bool(np.all(bucket_stats.counts >= _MIN_BUCKET_SAMPLES)):
        return _SeasonalProfile(bucket_stats.medians, bucket_stats, None, 0.0)
    global_med = float(np.nanmedian(values))
    tod_stats = _compute_bucket_stats(tod_slots, values, _SLOTS_PER_DAY)
    tod_filled = np.where(tod_stats.counts >= _MIN_BUCKET_SAMPLES, tod_stats.medians, global_med)
    profile = np.where(
        bucket_stats.counts >= _MIN_BUCKET_SAMPLES,
        bucket_stats.medians,
        np.concatenate((tod_filled, tod_filled)),
    )
    return _SeasonalProfile(profile, bucket_stats, tod_stats, global_med)


def _loo_medians(stats: _BucketStats, keys: NDArray[np.intp], vals: NDArray[np.float64]) -> NDArray[np.float64]:
    cnt = stats.counts[keys]
    lo, hi = stats.lo_val[keys], stats.hi_val[keys]
    prev_v, next_v = stats.prev_val[keys], stats.next_val[keys]
    even_out = np.where(vals <= lo, hi, lo)
    odd_out = np.where(
        vals < lo, 0.5 * (lo + next_v), np.where(vals > lo, 0.5 * (prev_v + lo), 0.5 * (prev_v + next_v))
    )
    return np.where(cnt >= _MIN_BUCKET_SAMPLES, np.where((cnt % 2) == 0, even_out, odd_out), np.nan)


def _loo_target_seasonal(
    seasonal: _SeasonalProfile,
    target_buckets: NDArray[np.intp],
    target_tods: NDArray[np.intp],
    target_vals: NDArray[np.float64],
) -> NDArray[np.float64]:
    s_targ = _loo_medians(seasonal.bucket_stats, target_buckets, target_vals)
    if seasonal.tod_stats is None:
        return s_targ
    loo_t = _loo_medians(seasonal.tod_stats, target_tods, target_vals)
    return np.where(np.isfinite(s_targ), s_targ, np.where(np.isfinite(loo_t), loo_t, seasonal.global_median))


def _estimate_obs_sigma(residuals: NDArray[np.float64]) -> float:
    if residuals.size >= 2:
        diffs = residuals[1:] - residuals[:-1]
        finite_d = diffs[np.isfinite(diffs)]
        if finite_d.size >= 2:
            med_d = float(np.median(finite_d))
            sigma = _MAD_SCALE * _INV_SQRT2 * float(np.median(np.abs(finite_d - med_d)))
            if sigma > _SIGMA_EPS:
                return sigma
    finite_r = residuals[np.isfinite(residuals)]
    if finite_r.size < 2:
        return 0.0
    med_r = float(np.median(finite_r))
    sigma_r = _MAD_SCALE * float(np.median(np.abs(finite_r - med_r)))
    if sigma_r > _SIGMA_EPS:
        return sigma_r
    std_r = float(np.std(finite_r))
    return std_r if std_r > _SIGMA_EPS else 0.0


def _resolve_config(
    config: FixedKalmanSeasonalConfig | None, overrides: Mapping[str, object]
) -> FixedKalmanSeasonalConfig:
    if config is not None and not isinstance(config, FixedKalmanSeasonalConfig):
        raise TypeError(f"config must be FixedKalmanSeasonalConfig, got {type(config).__name__}")
    base = config if config is not None else FixedKalmanSeasonalConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown parameters for {FIXED_KALMAN_SEASONAL_MODEL_NAME} forecaster: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return FixedKalmanSeasonalConfig.from_dict(merged)


class FixedKalmanSeasonalForecaster(Forecaster):

    def __init__(self, config: FixedKalmanSeasonalConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._spec = ForecasterSpec(
            name=FIXED_KALMAN_SEASONAL_MODEL_NAME,
            version=FIXED_KALMAN_SEASONAL_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Deseasonalized 2-state damped local linear trend Kalman filter with tail innovation calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FixedKalmanSeasonalConfig:
        return self._config

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None


class FixedKalmanSeasonalCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FIXED_KALMAN_SEASONAL_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FIXED_KALMAN_SEASONAL_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FIXED_KALMAN_SEASONAL_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FixedKalmanSeasonalForecaster):
            raise TypeError(f"Expected FixedKalmanSeasonalForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.config.to_dict(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FixedKalmanSeasonalForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid FixedKalmanSeasonalForecaster payload: {data!r}")
        return FixedKalmanSeasonalForecaster(config=FixedKalmanSeasonalConfig.from_dict(data))


def _build_fixed_kalman_seasonal(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return FixedKalmanSeasonalForecaster()
    return FixedKalmanSeasonalForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=FixedKalmanSeasonalForecaster().spec,
    factory=_build_fixed_kalman_seasonal,
    codecs=(FixedKalmanSeasonalCodec(),),
)
