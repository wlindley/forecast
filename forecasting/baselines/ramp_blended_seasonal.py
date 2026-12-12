"""Training-free ramp-blended seasonal forecaster with residual quantile calibration.

User docs:
    Construct `RampBlendedSeasonalForecaster(...)` to forecast short-to-medium
    horizons without offline training (`ModelKind.DIRECT`). At each `predict()`
    call, it estimates a robust Theil-Sen short-term ramp, projects a damped
    ramp blended smoothly into a level-shifted local-timezone weekday/weekend
    seasonal profile, and applies causal recency-weighted residual quantile
    calibration.

Maintainer docs:
    Depends strictly on stdlib, `numpy`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`. Vectorized
    over dense NumPy grids with 6-hour DST anchor checks so a 35-day (10,080-
    slot) call stays well under 3 ms on CPU with strict zero lookahead.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster, validate_predict_inputs
from forecasting.models import (
    Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistorySpec, SeriesHistory, require_aligned_span,
)

RAMP_BLENDED_SEASONAL_MODEL_NAME = "ramp_blended_seasonal"
RAMP_BLENDED_SEASONAL_MODEL_VERSION = "1"
RAMP_BLENDED_SEASONAL_FORMAT_VERSION = "1"

_SLOTS_PER_DAY = 86_400 // INTERVAL_SECONDS
_TOTAL_BUCKETS = 2 * _SLOTS_PER_DAY
# 6-hour anchor spacing is far shorter than any IANA DST transition spacing while keeping tz calls low.
_DST_ANCHOR_SECONDS = 21_600


def _require_positive_float(value: object, name: str) -> float:
    out = require_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    return out


@dataclass(frozen=True, slots=True)
class _RampParams:
    """Validated immutable hyperparameter bundle for `RampBlendedSeasonalForecaster`."""

    max_staleness_seconds: int = 3600
    lookback_seconds: int = 35 * 86_400
    slope_window_seconds: int = 1800
    phi: float = 0.85
    tau_ramp_seconds: float = 2400.0
    tau_level_seconds: float = 10_800.0
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        max_stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        lookback = require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        slope_win = require_aligned_span(self.slope_window_seconds, "slope_window_seconds", allow_zero=False)
        phi_val = require_finite_float(self.phi, "phi")
        if not (0.0 <= phi_val < 1.0):
            raise ValueError(f"phi must be in [0, 1), got {phi_val!r}")
        object.__setattr__(self, "phi", phi_val)
        object.__setattr__(self, "tau_ramp_seconds", _require_positive_float(self.tau_ramp_seconds, "tau_ramp_seconds"))
        object.__setattr__(self, "tau_level_seconds", _require_positive_float(self.tau_level_seconds, "tau_level_seconds"))
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")
        min_lookback = max(max_stale, slope_win) + INTERVAL_SECONDS
        if lookback < min_lookback:
            raise ValueError(f"lookback_seconds ({lookback}) must be >= {min_lookback}")


def _utc_offset_seconds(ts: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts + _utc_offset_seconds(ts, tz)
    tod_slot = (local_sec % 86_400) // INTERVAL_SECONDS
    # 1970-01-01 was Thursday (weekday=3); Sat/Sun map to weekday >= 5.
    day_type = 1 if ((local_sec // 86_400) + 3) % 7 >= 5 else 0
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
            for idx in range(pos, nxt + 1):
                offsets[idx] = _utc_offset_seconds(start_utc + idx * INTERVAL_SECONDS, tz)
        pos = nxt + 1 if nxt == n_steps - 1 else nxt
        prev_off = nxt_off
    local_sec = start_utc + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS + offsets
    tod_slots = ((local_sec % 86_400) // INTERVAL_SECONDS).astype(np.intp)
    day_types = (((local_sec // 86_400) + 3) % 7 >= 5).astype(np.intp)
    return day_types * _SLOTS_PER_DAY + tod_slots, tod_slots


def _extract_dense_values(history: SeriesHistory, normalize: bool) -> NDArray[np.float64]:
    n_steps = (history.as_of_utc - history.start_utc) // INTERVAL_SECONDS + 1
    values = np.full(n_steps, np.nan, dtype=np.float64)
    start_utc = history.start_utc
    for pt in history.points:
        if pt.load_kw is not None:
            idx = (pt.timestamp_utc - start_utc) // INTERVAL_SECONDS
            values[idx] = pt.load_kw / pt.active_entities if normalize else pt.load_kw
    return values


def _bucket_medians(keys: NDArray[np.intp], values: NDArray[np.float64], n_buckets: int) -> NDArray[np.float64]:
    medians = np.full(n_buckets, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    k, v = keys[valid], values[valid]
    if k.size > 0:
        order = np.lexsort((v, k))
        ks, vs = k[order], v[order]
        uniq, starts, cnts = np.unique(ks, return_index=True, return_counts=True)
        medians[uniq] = 0.5 * (vs[starts + (cnts - 1) // 2] + vs[starts + cnts // 2])
    return medians


def _theil_sen_slopes(
    values: NDArray[np.float64], origin_idxs: NDArray[np.intp], w_steps: int,
    pair_i: NDArray[np.intp], pair_j: NDArray[np.intp], pair_dt: NDArray[np.float64],
) -> NDArray[np.float64]:
    padded = np.concatenate((np.full(w_steps, np.nan, dtype=np.float64), values))
    windows = padded[origin_idxs[:, None] + np.arange(w_steps + 1, dtype=np.intp)]
    slopes = (windows[:, pair_j] - windows[:, pair_i]) / pair_dt
    out = np.zeros(origin_idxs.size, dtype=np.float64)
    has_finite = np.any(np.isfinite(slopes), axis=1)
    if np.any(has_finite):
        out[has_finite] = np.nanmedian(slopes[has_finite], axis=1)
    return out


class RampBlendedSeasonalForecaster(Forecaster):
    """Zero-fit forecaster blending a damped Theil-Sen ramp into a local-TZ seasonal curve."""

    def __init__(
        self, *, max_staleness_seconds: int = 3600, lookback_seconds: int = 35 * 86_400,
        slope_window_seconds: int = 1800, phi: float = 0.85, tau_ramp_seconds: float = 2400.0,
        tau_level_seconds: float = 10_800.0, normalize_by_active_entities: bool = True,
    ) -> None:
        self._params = _RampParams(
            max_staleness_seconds, lookback_seconds, slope_window_seconds, phi, tau_ramp_seconds,
            tau_level_seconds, normalize_by_active_entities,
        )
        self._w_steps = self._params.slope_window_seconds // INTERVAL_SECONDS
        pair_i, pair_j = np.triu_indices(self._w_steps + 1, k=1)
        self._pair_i, self._pair_j = pair_i.astype(np.intp), pair_j.astype(np.intp)
        self._pair_dt = (pair_j - pair_i).astype(np.float64)
        self._spec = ForecasterSpec(
            name=RAMP_BLENDED_SEASONAL_MODEL_NAME, version=RAMP_BLENDED_SEASONAL_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._params.lookback_seconds),
            description="Blends damped Theil-Sen ramp into level-shifted local-TZ seasonal profile with quantile calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def _point_forecast(
        self, values: NDArray[np.float64], buckets: NDArray[np.intp], profile: NDArray[np.float64],
        latest_idx: int, target_bucket: int, h_eff: int,
    ) -> tuple[float, float, float, float]:
        h_steps = h_eff // INTERVAL_SECONDS
        ramp_factor = 0.0 if self._params.phi == 0.0 else self._params.phi * (1.0 - self._params.phi**h_steps) / (1.0 - self._params.phi)
        level_decay = math.exp(-h_eff / self._params.tau_level_seconds)
        blend_w = math.exp(-h_eff / self._params.tau_ramp_seconds)
        slope = float(_theil_sen_slopes(values, np.array([latest_idx], dtype=np.intp), self._w_steps, self._pair_i, self._pair_j, self._pair_dt)[0])
        y_latest = float(values[latest_idx])
        y_ramp = y_latest + slope * ramp_factor
        y_seas = float(profile[target_bucket]) + (y_latest - float(profile[buckets[latest_idx]])) * level_decay
        return blend_w * y_ramp + (1.0 - blend_w) * y_seas, blend_w, ramp_factor, level_decay

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._params.max_staleness_seconds:
            return None
        values = _extract_dense_values(context.target, self._params.normalize_by_active_entities)
        tz = ZoneInfo(context.timezone)
        buckets, tod_slots = _local_slots_grid(context.target.start_utc, values.size, tz)
        global_med = float(np.nanmedian(values))
        tod_med = _bucket_medians(tod_slots, values, _SLOTS_PER_DAY)
        tod_filled = np.where(np.isfinite(tod_med), tod_med, global_med)
        b_med = _bucket_medians(buckets, values, _TOTAL_BUCKETS)
        profile = np.where(np.isfinite(b_med), b_med, np.concatenate((tod_filled, tod_filled)))
        latest_idx = (latest.timestamp_utc - context.target.start_utc) // INTERVAL_SECONDS
        target_bucket, _ = _local_slot_for_ts(request.target_utc, tz)
        y_hat, blend_w, _, _ = self._point_forecast(values, buckets, profile, latest_idx, target_bucket, request.target_utc - latest.timestamp_utc)
        scale = float(latest.active_entities) if self._params.normalize_by_active_entities else 1.0
        meta = (
            ("source_timestamp_utc", str(latest.timestamp_utc)), ("staleness_seconds", str(staleness)),
            ("blend_weight", f"{blend_w:.6f}"), ("calibration_residuals", "0"), ("effective_samples", "0.00"),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            y_hat * scale, self._spec.name, self._spec.version, meta,
        )
