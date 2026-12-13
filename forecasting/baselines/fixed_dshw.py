from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import json
import math
from typing import Literal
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
    HistoryPoint,
    HistorySpec,
    require_aligned_span,
)

FIXED_DSHW_MODEL_NAME = "fixed_dshw"
FIXED_DSHW_MODEL_VERSION = "1"
FIXED_DSHW_FORMAT_VERSION = "1"

TailMethod = Literal["pwm_gpd", "conformal"]

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_SLOTS_PER_WEEK = 7 * _SLOTS_PER_DAY
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_MAD_TO_SIGMA = 1.4826
_VOL_FLOOR_RATIO = 0.25
_VOL_MIN_EPS = 1e-6
_MIN_BUCKET_SAMPLES = 5
_MIN_TAIL_EXCEEDANCES = 15
_MIN_GPD_SHAPE = -0.25


def _require_unit_float(value: object, name: str, *, allow_zero: bool) -> float:
    val = require_finite_float(value, name)
    lo_ok = val >= 0.0 if allow_zero else val > 0.0
    if not (lo_ok and val < 1.0):
        bound = "[0, 1)" if allow_zero else "(0, 1)"
        raise ValueError(f"{name} must be in {bound}, got {val!r}")
    return val


def _require_tail_method(value: object) -> TailMethod:
    if value in ("pwm_gpd", "conformal"):
        return value
    raise ValueError(f"tail_method must be 'pwm_gpd' or 'conformal', got {value!r}")


@dataclass(frozen=True)
class FixedDshwConfig:

    lookback_seconds: int = 35 * _SECONDS_PER_DAY
    min_history_seconds: int = 14 * _SECONDS_PER_DAY
    burn_in_seconds: int = 7 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    alpha: float = 0.15
    beta: float = 0.01
    phi: float = 0.90
    delta_1: float = 0.10
    delta_2: float = 0.05
    calibration_stride_seconds: int = 1800
    weight_half_life_days: float = 14.0
    min_calibration_samples: int = 24
    normalize_by_active_entities: bool = True
    tail_method: TailMethod = "pwm_gpd"
    tail_threshold_quantile: float = 0.90
    max_gpd_shape: float = 0.35

    def __post_init__(self) -> None:
        self._validate_spans()
        self._validate_smoothing_and_tail()

    def _validate_spans(self) -> None:
        lb = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        min_h = require_aligned_span(self.min_history_seconds, "min_history_seconds", allow_zero=False)
        burn = require_aligned_span(self.burn_in_seconds, "burn_in_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        require_aligned_span(self.calibration_stride_seconds, "calibration_stride_seconds", allow_zero=False)
        if min_h > lb:
            raise ValueError(f"min_history_seconds ({min_h}) must be <= lookback_seconds ({lb})")
        if burn >= min_h:
            raise ValueError(f"burn_in_seconds ({burn}) must be < min_history_seconds ({min_h})")
        if stale > lb:
            raise ValueError(f"max_staleness_seconds ({stale}) must be <= lookback_seconds ({lb})")
        require_pos_int(self.min_calibration_samples, "min_calibration_samples")

    def _validate_smoothing_and_tail(self) -> None:
        object.__setattr__(self, "alpha", _require_unit_float(self.alpha, "alpha", allow_zero=False))
        object.__setattr__(self, "beta", _require_unit_float(self.beta, "beta", allow_zero=True))
        object.__setattr__(self, "phi", _require_unit_float(self.phi, "phi", allow_zero=True))
        object.__setattr__(self, "delta_1", _require_unit_float(self.delta_1, "delta_1", allow_zero=True))
        object.__setattr__(self, "delta_2", _require_unit_float(self.delta_2, "delta_2", allow_zero=True))
        hl = require_finite_float(self.weight_half_life_days, "weight_half_life_days")
        if hl <= 0.0:
            raise ValueError(f"weight_half_life_days must be > 0, got {hl!r}")
        object.__setattr__(self, "weight_half_life_days", hl)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        _require_tail_method(self.tail_method)
        q0 = require_finite_float(self.tail_threshold_quantile, "tail_threshold_quantile")
        if not (0.5 < q0 <= 0.99):
            raise ValueError(f"tail_threshold_quantile must be in (0.5, 0.99], got {q0!r}")
        object.__setattr__(self, "tail_threshold_quantile", q0)
        max_xi = require_finite_float(self.max_gpd_shape, "max_gpd_shape")
        if not (0.0 < max_xi <= 0.5):
            raise ValueError(f"max_gpd_shape must be in (0.0, 0.5], got {max_xi!r}")
        object.__setattr__(self, "max_gpd_shape", max_xi)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FixedDshwConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid FixedDshwConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FixedDshwConfig))


@dataclass(frozen=True, slots=True)
class _DshwState:
    level: float
    trend: float
    daily: list[float]
    weekly: list[float]
    missing_run: int


@dataclass(frozen=True, slots=True)
class _FilterPlan:
    alpha: float
    phi: float
    ab: float
    d1_step: float
    d2_step: float
    phi_sum: float
    h_steps: int
    init_steps: int
    stride: int
    max_missing: int
    max_orig: int
    first_s: int


@dataclass(frozen=True, slots=True)
class _FilterResult:
    level: float
    trend: float
    daily: list[float]
    weekly: list[float]
    errs: NDArray[np.float64]
    err_tods: NDArray[np.intp]
    err_ages: NDArray[np.float64]


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_tod_tow_single(ts_utc: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts_utc + _utc_offset_seconds(ts_utc, tz)
    local_day = local_sec // _SECONDS_PER_DAY
    tod = (local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS
    return tod, ((local_day + 3) % 7) * _SLOTS_PER_DAY + tod


def _utc_offsets_grid(ts_start: int, n_steps: int, tz: ZoneInfo) -> NDArray[np.int64]:
    offsets = np.empty(n_steps, dtype=np.int64)
    anchor = _DST_ANCHOR_SECONDS // INTERVAL_SECONDS
    pos, prev_off = 0, _utc_offset_seconds(ts_start, tz)
    while pos < n_steps:
        nxt = min(pos + anchor, n_steps - 1)
        nxt_off = prev_off if nxt == pos else _utc_offset_seconds(ts_start + nxt * INTERVAL_SECONDS, tz)
        if nxt_off == prev_off:
            offsets[pos : nxt + 1] = prev_off
        else:
            lo, hi = pos, nxt
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _utc_offset_seconds(ts_start + mid * INTERVAL_SECONDS, tz) == prev_off:
                    lo = mid
                else:
                    hi = mid
            offsets[pos:hi] = prev_off
            offsets[hi : nxt + 1] = nxt_off
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    return offsets


def _local_tod_tow_grid(ts_start: int, n_steps: int, tz: ZoneInfo) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    offsets = _utc_offsets_grid(ts_start, n_steps, tz)
    local_sec = ts_start + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_day = local_sec // _SECONDS_PER_DAY
    tod = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    tow = (((local_day + 3) % 7) * _SLOTS_PER_DAY + tod).astype(np.intp)
    return tod, tow


def _first_valid_timestamp(points: tuple[HistoryPoint, ...]) -> int | None:
    for pt in points:
        if pt.load_kw is not None:
            return pt.timestamp_utc
    return None


def _extract_dense_window(
    context: ForecastContext, cfg: FixedDshwConfig, normalize: bool,
) -> tuple[int, NDArray[np.float64]] | None:
    points = context.target.points
    first_valid_ts = _first_valid_timestamp(points)
    if first_valid_ts is None:
        return None
    if context.as_of_utc - first_valid_ts + INTERVAL_SECONDS < cfg.min_history_seconds:
        return None
    ts_start = max(first_valid_ts, context.as_of_utc + INTERVAL_SECONDS - cfg.lookback_seconds)
    n_steps = (context.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    if points and (points[-1].timestamp_utc - points[0].timestamp_utc) == (len(points) - 1) * INTERVAL_SECONDS:
        lo = (ts_start - points[0].timestamp_utc) // INTERVAL_SECONDS
        hi = lo + n_steps
        if 0 <= lo and hi <= len(points):
            sub = points[lo:hi]
            if normalize:
                arr = np.fromiter((math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in sub), dtype=np.float64, count=n_steps)
            else:
                arr = np.fromiter((math.nan if p.load_kw is None else p.load_kw for p in sub), dtype=np.float64, count=n_steps)
            return ts_start, arr
    buf = [math.nan] * n_steps
    for pt in points:
        if pt.load_kw is None or pt.timestamp_utc < ts_start:
            continue
        idx = (pt.timestamp_utc - ts_start) // INTERVAL_SECONDS
        if idx < n_steps:
            buf[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return ts_start, np.asarray(buf, dtype=np.float64)


def _initialize_dshw_state(
    values: NDArray[np.float64], tod: NDArray[np.intp], tow: NDArray[np.intp], init_steps: int,
) -> _DshwState | None:
    yi, todi, towi = values[:init_steps], tod[:init_steps], tow[:init_steps]
    valid = np.isfinite(yi)
    if not bool(valid.any()):
        return None
    yv, todv, towv = yi[valid], todi[valid], towi[valid]
    week_level = float(np.mean(yv))
    d_cnt = np.bincount(todv, minlength=_SLOTS_PER_DAY)
    d_sum = np.bincount(todv, weights=yv - week_level, minlength=_SLOTS_PER_DAY)
    d = np.where(d_cnt > 0, d_sum / np.maximum(d_cnt, 1), 0.0)
    d = d - float(np.mean(d))
    w_cnt = np.bincount(towv, minlength=_SLOTS_PER_WEEK)
    w_sum = np.bincount(towv, weights=yv - week_level - d[todv], minlength=_SLOTS_PER_WEEK)
    w_mat = np.where(w_cnt > 0, w_sum / np.maximum(w_cnt, 1), 0.0).reshape(7, _SLOTS_PER_DAY)
    w = (w_mat - np.mean(w_mat, axis=0, keepdims=True)).ravel()
    tail_n = min(_SLOTS_PER_DAY, init_steps)
    y_tail, v_tail = yi[-tail_n:], valid[-tail_n:]
    if bool(v_tail.any()):
        l0 = float(np.mean(y_tail[v_tail] - d[todi[-tail_n:][v_tail]] - w[towi[-tail_n:][v_tail]]))
    else:
        l0 = week_level
    last_valid_pos = int(np.flatnonzero(valid)[-1])
    return _DshwState(l0, 0.0, d.tolist(), w.tolist(), init_steps - 1 - last_valid_pos)




def _resolve_config(config: FixedDshwConfig | None, overrides: Mapping[str, object]) -> FixedDshwConfig:
    if config is not None and not isinstance(config, FixedDshwConfig):
        raise TypeError(f"config must be FixedDshwConfig, got {type(config).__name__}")
    base = config if config is not None else FixedDshwConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown FixedDshwConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return FixedDshwConfig.from_dict(merged)


class FixedDshwForecaster(Forecaster):

    def __init__(self, config: FixedDshwConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        self._spec = ForecasterSpec(
            name=FIXED_DSHW_MODEL_NAME,
            version=FIXED_DSHW_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.lookback_seconds),
            description="Zero-fit additive damped-trend Double-Seasonal Holt-Winters with ToD MAD tail calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FixedDshwConfig:
        return self._config

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, filt: _FilterResult,
        sigma_tod: NDArray[np.float64], q_u: float, n_eff: float, tail_used: str,

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None
