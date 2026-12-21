from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_non_neg_int, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_predict_inputs,
)
from forecasting.baselines._tail_math import (
    DEFAULT_GPD_XI_MAX,
    compute_smoothed_tod_sigma,
    shrink_gpd_shape,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    effective_normalize_by_active_entities,
    require_aligned_span,
)

FOURIER_HARMONIC_MODEL_NAME = "fourier_harmonic"
FOURIER_HARMONIC_MODEL_VERSION = "1"
FOURIER_HARMONIC_FORMAT_VERSION = "1"

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_SLOTS_PER_WEEK = 7 * _SLOTS_PER_DAY
_SECONDS_PER_WEEK = 7 * _SECONDS_PER_DAY
_MAX_DIURNAL_HARMONICS = _SLOTS_PER_DAY // 2
_MAX_WEEKLY_HARMONICS = _SLOTS_PER_WEEK // 2
_DST_ANCHOR_SECONDS = 2 * _SECONDS_PER_DAY
_GPD_MIN_EXCEEDANCES = 10
_GPD_XI_MIN = -0.15
_GPD_XI_MAX = DEFAULT_GPD_XI_MAX
_GPD_EPS = 1e-12
_GET_LOAD = attrgetter("load_kw")


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _require_bounded_float(
    value: object, name: str, lo: float, hi: float, *, include_lo: bool, include_hi: bool
) -> float:
    out = require_finite_float(value, name)
    lo_ok = out >= lo if include_lo else out > lo
    hi_ok = out <= hi if include_hi else out < hi
    if not (lo_ok and hi_ok):
        lbr = "[" if include_lo else "("
        rbr = "]" if include_hi else ")"
        raise ValueError(f"{name} must be in {lbr}{lo}, {hi}{rbr}, got {out!r}")
    return out


def _require_harmonic_count(value: object, name: str, upper: int) -> int:
    count = require_non_neg_int(value, name)
    if count > upper:
        raise ValueError(f"{name} must be <= {upper}, got {count!r}")
    return count


@dataclass(frozen=True)
class FourierHarmonicConfig:

    n_weeks: int = 4
    diurnal_harmonics: int = 8
    weekly_harmonics: int = 4
    phi: float = 0.92
    max_staleness_seconds: int = 3600
    max_missing_fraction: float = 0.15
    residual_stride_seconds: int = 1800
    residual_half_life_days: float = 14.0
    min_residual_samples: int = 24
    tail_threshold_quantile: float = 0.90
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        self._validate_spectral_and_spans()
        self._validate_calibration()

    def _validate_spectral_and_spans(self) -> None:
        require_pos_int(self.n_weeks, "n_weeks")
        _require_harmonic_count(self.diurnal_harmonics, "diurnal_harmonics", _MAX_DIURNAL_HARMONICS)
        _require_harmonic_count(self.weekly_harmonics, "weekly_harmonics", _MAX_WEEKLY_HARMONICS)
        phi = _require_bounded_float(self.phi, "phi", 0.0, 1.0, include_lo=True, include_hi=False)
        object.__setattr__(self, "phi", phi)
        require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        miss = _require_bounded_float(
            self.max_missing_fraction, "max_missing_fraction", 0.0, 1.0, include_lo=True, include_hi=False
        )
        object.__setattr__(self, "max_missing_fraction", miss)

    def _validate_calibration(self) -> None:
        require_aligned_span(self.residual_stride_seconds, "residual_stride_seconds", allow_zero=False)
        hl = require_finite_float(self.residual_half_life_days, "residual_half_life_days")
        if hl <= 0.0:
            raise ValueError(f"residual_half_life_days must be > 0, got {hl!r}")
        object.__setattr__(self, "residual_half_life_days", hl)
        require_pos_int(self.min_residual_samples, "min_residual_samples")
        q0 = _require_bounded_float(
            self.tail_threshold_quantile, "tail_threshold_quantile", 0.5, 0.99, include_lo=False, include_hi=True
        )
        object.__setattr__(self, "tail_threshold_quantile", q0)
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FourierHarmonicConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid FourierHarmonicConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FourierHarmonicConfig))


@dataclass(frozen=True, slots=True)
class _WindowData:
    raw: NDArray[np.float64]
    filled: NDArray[np.float64]
    win_start: int
    eff_weeks: int
    anchor_idx: int
    missing_frac: float
    scale: float


def _extract_values(points: tuple[HistoryPoint, ...], normalize: bool) -> NDArray[np.float64]:
    count = len(points)
    if normalize:
        return np.fromiter(
            (math.nan if p.load_kw is None else p.load_kw / p.active_entities for p in points),
            dtype=np.float64,
            count=count,
        )
    return np.fromiter(map(_GET_LOAD, points), dtype=np.float64, count=count)


def _extract_window(
    context: ForecastContext, latest: HistoryPoint, cfg: FourierHarmonicConfig
) -> _WindowData | None:
    avail_slots = (context.as_of_utc - context.target.start_utc) // INTERVAL_SECONDS + 1
    eff_weeks = min(cfg.n_weeks, avail_slots // _SLOTS_PER_WEEK)
    if eff_weeks < 1:
        return None
    n = eff_weeks * _SLOTS_PER_WEEK
    win_start = context.as_of_utc - (n - 1) * INTERVAL_SECONDS
    anchor_idx = (latest.timestamp_utc - win_start) // INTERVAL_SECONDS
    if anchor_idx < 0 or anchor_idx >= n:
        return None
    dense = context.target.as_dense_grid()
    tail_pad = (context.as_of_utc - context.target.as_of_utc) // INTERVAL_SECONDS
    take = n - tail_pad
    if take <= 0 or len(dense) < take:
        return None
    use_norm = effective_normalize_by_active_entities(cfg.normalize_by_active_entities, context)
    extracted = _extract_values(dense[-take:], use_norm)
    if tail_pad == 0:
        raw = extracted
    else:
        raw = np.full(n, np.nan, dtype=np.float64)
        raw[:take] = extracted
    return _interpolate_window(raw, win_start, eff_weeks, anchor_idx, float(latest.active_entities) if use_norm else 1.0, cfg)


def _interpolate_window(
    raw: NDArray[np.float64],
    win_start: int,
    eff_weeks: int,
    anchor_idx: int,
    scale: float,
    cfg: FourierHarmonicConfig,
) -> _WindowData | None:
    n = raw.size
    missing = ~np.isfinite(raw)
    missing_count = int(np.count_nonzero(missing))
    missing_frac = missing_count / float(n)
    if missing_frac > cfg.max_missing_fraction or not math.isfinite(float(raw[anchor_idx])):
        return None
    if missing_count == 0:
        return _WindowData(raw, raw, win_start, eff_weeks, anchor_idx, 0.0, scale)
    valid_idx = np.flatnonzero(~missing)
    if valid_idx.size < 2:
        return None
    filled = raw.copy()
    missing_idx = np.flatnonzero(missing)
    filled[missing_idx] = np.interp(missing_idx, valid_idx, raw[valid_idx])
    return _WindowData(raw, filled, win_start, eff_weeks, anchor_idx, missing_frac, scale)


def _utc_offset_seconds(ts: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _constant_window_offset(win_start: int, as_of_utc: int, tz: ZoneInfo) -> int | None:
    first_off = _utc_offset_seconds(win_start, tz)
    probe = win_start + _SECONDS_PER_WEEK
    while probe < as_of_utc:
        if _utc_offset_seconds(probe, tz) != first_off:
            return None
        probe += _SECONDS_PER_WEEK
    return first_off if _utc_offset_seconds(as_of_utc, tz) == first_off else None


def _utc_offset_array(win_start: int, n: int, tz: ZoneInfo) -> NDArray[np.int64]:
    offsets = np.empty(n, dtype=np.int64)
    anchor_step = _DST_ANCHOR_SECONDS // INTERVAL_SECONDS
    pos, prev_off = 0, _utc_offset_seconds(win_start, tz)
    while pos < n:
        nxt = min(pos + anchor_step, n - 1)
        nxt_off = prev_off if nxt == pos else _utc_offset_seconds(win_start + nxt * INTERVAL_SECONDS, tz)
        if nxt_off == prev_off:
            offsets[pos : nxt + 1] = prev_off
        else:
            lo, hi = pos, nxt
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _utc_offset_seconds(win_start + mid * INTERVAL_SECONDS, tz) == prev_off:
                    lo = mid
                else:
                    hi = mid
            offsets[pos:hi] = prev_off
            offsets[hi : nxt + 1] = nxt_off
        pos = nxt + 1 if nxt == n - 1 else nxt
        prev_off = nxt_off
    return offsets


def _harmonic_bins(eff_weeks: int, diurnal_harmonics: int, weekly_harmonics: int) -> NDArray[np.intp]:
    parts: list[NDArray[np.intp]] = [np.array([0], dtype=np.intp)]
    if weekly_harmonics > 0:
        parts.append(np.arange(1, weekly_harmonics + 1, dtype=np.intp) * eff_weeks)
    if diurnal_harmonics > 0:
        parts.append(np.arange(1, diurnal_harmonics + 1, dtype=np.intp) * (7 * eff_weeks))
    return np.unique(np.concatenate(parts))


def _eval_harmonics_at(
    bins: NDArray[np.intp], coeffs: NDArray[np.complex128], n: int, u: float
) -> float:
    angles = (2.0 * math.pi / float(n)) * bins * u
    scale = np.where((bins == 0) | (bins * 2 == n), 1.0, 2.0)
    return float(np.sum(scale * (coeffs.real * np.cos(angles) - coeffs.imag * np.sin(angles))) / float(n))


def _truncated_fft(
    series: NDArray[np.float64], bins: NDArray[np.intp]
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    spectrum = np.fft.rfft(series)
    truncated = np.zeros_like(spectrum)
    kept = spectrum[bins]
    truncated[bins] = kept
    return np.fft.irfft(truncated, n=series.size), kept


def _build_local_grid(
    raw: NDArray[np.float64], local_slot: NDArray[np.int64], n: int
) -> NDArray[np.float64] | None:
    valid = np.isfinite(raw) & (local_slot >= 0) & (local_slot < n)
    if not bool(np.any(valid)):
        return None
    slots = local_slot[valid].astype(np.intp)
    counts = np.bincount(slots, minlength=n)
    present = counts > 0
    if int(np.count_nonzero(present)) < 2:
        return None
    sums = np.bincount(slots, weights=raw[valid], minlength=n)
    grid = np.empty(n, dtype=np.float64)
    grid[present] = sums[present] / counts[present]
    if not bool(np.all(present)):
        missing_idx = np.flatnonzero(~present)
        present_idx = np.flatnonzero(present)
        grid[missing_idx] = np.interp(missing_idx, present_idx, grid[present_idx])
    return grid


def _eval_target_seasonal(
    seasonal_grid: NDArray[np.float64],
    bins: NDArray[np.intp],
    kept_coeffs: NDArray[np.complex128],
    delta_sec: int,
) -> float:
    n = seasonal_grid.size
    if delta_sec % INTERVAL_SECONDS == 0:
        return float(seasonal_grid[(delta_sec // INTERVAL_SECONDS) % n])
    return _eval_harmonics_at(bins, kept_coeffs, n, delta_sec / float(INTERVAL_SECONDS))


def _compute_seasonal(
    win: _WindowData, as_of_utc: int, target_utc: int, tz: ZoneInfo, cfg: FourierHarmonicConfig
) -> tuple[NDArray[np.float64], float, NDArray[np.intp], int] | None:
    n = win.filled.size
    bins = _harmonic_bins(win.eff_weeks, cfg.diurnal_harmonics, cfg.weekly_harmonics)
    target_off = _utc_offset_seconds(target_utc, tz)
    target_tod = int(((target_utc + target_off) % _SECONDS_PER_DAY) // INTERVAL_SECONDS)
    const_off = _constant_window_offset(win.win_start, as_of_utc, tz)
    if const_off is not None:
        seasonal_utc, kept = _truncated_fft(win.filled, bins)
        delta_sec = (target_utc - win.win_start) + (target_off - const_off)
        local_sec = win.win_start + const_off + np.arange(n, dtype=np.int64) * INTERVAL_SECONDS
        tod_slots = ((local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
        return seasonal_utc, _eval_target_seasonal(seasonal_utc, bins, kept, delta_sec), tod_slots, target_tod
    offsets = _utc_offset_array(win.win_start, n, tz)
    ref_off = int(offsets[-1])
    local_start = (as_of_utc + ref_off) - (n - 1) * INTERVAL_SECONDS
    local_sec = win.win_start + np.arange(n, dtype=np.int64) * INTERVAL_SECONDS + offsets
    local_slot = (local_sec - local_start) // INTERVAL_SECONDS
    local_grid = _build_local_grid(win.raw, local_slot, n)
    if local_grid is None:
        return None
    seasonal_local, kept = _truncated_fft(local_grid, bins)
    seasonal_utc = seasonal_local[local_slot % n]
    delta_sec = (target_utc + target_off) - local_start
    tod_slots = ((local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    return seasonal_utc, _eval_target_seasonal(seasonal_local, bins, kept, delta_sec), tod_slots, target_tod


def _fit_gpd_quantile(
    r_sorted: NDArray[np.float64], w_norm: NDArray[np.float64], mid_cdf: NDArray[np.float64], target_q: float, q0: float
) -> float | None:
    u = float(np.interp(q0, mid_cdf, r_sorted))
    exc_mask = r_sorted > u
    n_exc = int(np.count_nonzero(exc_mask))
    if n_exc < _GPD_MIN_EXCEEDANCES:
        return None
    exceedances, v = r_sorted[exc_mask] - u, w_norm[exc_mask]
    v_sum = float(np.sum(v))
    if v_sum <= 0.0:
        return None
    v = v / v_sum
    f_mid = np.cumsum(v) - 0.5 * v
    a0 = float(np.sum(v * exceedances))
    a1 = float(np.sum(v * (1.0 - f_mid) * exceedances))
    denom = a0 - 2.0 * a1
    if a0 <= _GPD_EPS or denom <= _GPD_EPS:
        return None
    xi = shrink_gpd_shape(2.0 - a0 / denom, n_exc, _GPD_XI_MIN, _GPD_XI_MAX)
    sigma = a0 * (1.0 - xi)
    tail_ratio = max(1.0, (1.0 - q0) / (1.0 - target_q))
    return u + sigma * math.log(tail_ratio) if abs(xi) < 1e-6 else u + (sigma / xi) * (tail_ratio**xi - 1.0)


def _weighted_tail_quantile(
    residuals: NDArray[np.float64],
    weights: NDArray[np.float64],
    target_q: float,
    overlap: float,
    q0: float,
) -> tuple[float, float, str]:
    order = np.argsort(residuals, kind="mergesort")
    r_sorted = residuals[order]
    w_sorted = weights[order]
    w_sum = float(np.sum(w_sorted))
    w_norm = w_sorted / w_sum
    mid_cdf = np.cumsum(w_norm) - 0.5 * w_norm
    n_eff_raw = (w_sum * w_sum) / float(np.sum(w_sorted * w_sorted))
    n_eff = max(1.0, n_eff_raw / max(1.0, overlap))
    q_emp = float(np.interp(target_q, mid_cdf, r_sorted))
    if target_q <= q0:
        return q_emp, n_eff, "empirical"
    q_gpd = _fit_gpd_quantile(r_sorted, w_norm, mid_cdf, target_q, q0)
    if q_gpd is None or not math.isfinite(q_gpd):
        return q_emp, n_eff, "empirical"
    return q_gpd, n_eff, "gpd"


def _calibrate_residuals(
    remainder: NDArray[np.float64], tod_slots: NDArray[np.intp], target_tod: int,
    h_steps: int, decay: float, target_q: float, cfg: FourierHarmonicConfig,
) -> tuple[float, int, float, str, float] | None:
    n = remainder.size
    max_s = (n - 1) - h_steps
    if max_s < 0:
        return None
    stride_steps = cfg.residual_stride_seconds // INTERVAL_SECONDS
    origins = np.arange(max_s % stride_steps, max_s + 1, stride_steps, dtype=np.intp)
    targets = origins + h_steps
    valid = np.isfinite(remainder[origins]) & np.isfinite(remainder[targets])
    origins, targets = origins[valid], targets[valid]
    if origins.size < cfg.min_residual_samples:
        return None
    residuals = remainder[targets] - decay * remainder[origins]
    sigma_tod, sigma_global = compute_smoothed_tod_sigma(residuals, tod_slots[targets], stride_steps=stride_steps)
    target_sigma = float(sigma_tod[target_tod]) if sigma_global > 0.0 else 0.0
    std_res = residuals / sigma_tod[tod_slots[targets]] if sigma_global > 0.0 else residuals
    decay_rate = math.log(2.0) * INTERVAL_SECONDS / (cfg.residual_half_life_days * float(_SECONDS_PER_DAY))
    weights = np.exp(-((n - 1) - targets) * decay_rate)
    overlap = max(1.0, h_steps / float(stride_steps))
    q_z, n_eff, tail_mode = _weighted_tail_quantile(std_res, weights, target_q, overlap, cfg.tail_threshold_quantile)
    q_res = target_sigma * q_z if sigma_global > 0.0 else q_z
    return q_res, int(residuals.size), n_eff, tail_mode, target_sigma


def _resolve_config(
    config: FourierHarmonicConfig | None, overrides: Mapping[str, object]
) -> FourierHarmonicConfig:
    if config is not None and not isinstance(config, FourierHarmonicConfig):
        raise TypeError(f"config must be FourierHarmonicConfig, got {type(config).__name__}")
    base = config if config is not None else FourierHarmonicConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown FourierHarmonicConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return FourierHarmonicConfig.from_dict(merged)


class FourierHarmonicForecaster(Forecaster):

    def __init__(self, config: FourierHarmonicConfig | None = None, **overrides: object) -> None:
        self._config = _resolve_config(config, overrides)
        lookback = max(
            self._config.n_weeks * _SECONDS_PER_WEEK,
            self._config.max_staleness_seconds + INTERVAL_SECONDS,
        )
        self._spec = ForecasterSpec(
            name=FOURIER_HARMONIC_MODEL_NAME,
            version=FOURIER_HARMONIC_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=lookback),
            description="Truncated diurnal+weekly FFT seasonal model with AR(1) remainder decay and GPD tail calibration.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> FourierHarmonicConfig:
        return self._config

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        win = _extract_window(context, latest, self._config)
        if win is None:
            return None
        tz = ZoneInfo(context.timezone)
        seasonal_out = _compute_seasonal(win, context.as_of_utc, request.target_utc, tz, self._config)
        if seasonal_out is None:
            return None
        seasonal_utc, s_target, tod_slots, target_tod = seasonal_out
        remainder = win.raw - seasonal_utc
        h_eff_steps = (request.target_utc - latest.timestamp_utc) // INTERVAL_SECONDS
        decay = self._config.phi**h_eff_steps
        cal = _calibrate_residuals(remainder, tod_slots, target_tod, h_eff_steps, decay, request.target_quantile, self._config)
        if cal is None:
            return None
        return self._build_forecast(context, request, latest, win, s_target, decay * float(remainder[win.anchor_idx]), staleness, cal)

    def _build_forecast(
        self, context: ForecastContext, request: ForecastRequest, latest: HistoryPoint,
        win: _WindowData, s_target: float, ar1_norm: float, staleness: int, cal: tuple[float, int, float, str, float],
    ) -> Forecast:
        q_res, n_res, n_eff, tail_mode, target_sigma = cal
        predicted_kw = (s_target + ar1_norm + q_res) * win.scale
        metadata = (
            ("source_timestamp_utc", str(latest.timestamp_utc)), ("staleness_seconds", str(staleness)),
            ("weeks_used", str(win.eff_weeks)), ("missing_fraction", f"{win.missing_frac:.6f}"),
            ("seasonal_kw", f"{s_target * win.scale:.6f}"), ("ar1_component_kw", f"{ar1_norm * win.scale:.6f}"),
            ("residual_quantile_kw", f"{q_res * win.scale:.6f}"), ("sigma_tod_kw", f"{target_sigma * win.scale:.6f}"),
            ("residual_samples", str(n_res)), ("effective_samples", f"{n_eff:.2f}"), ("tail_mode", tail_mode),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=metadata,
        )


class FourierHarmonicCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return FOURIER_HARMONIC_MODEL_NAME

    @property
    def model_version(self) -> str:
        return FOURIER_HARMONIC_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FOURIER_HARMONIC_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, FourierHarmonicForecaster):
            raise TypeError(f"Expected FourierHarmonicForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": FOURIER_HARMONIC_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> FourierHarmonicForecaster:
        if manifest.format_version != FOURIER_HARMONIC_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != FOURIER_HARMONIC_FORMAT_VERSION:
            raise ValueError(f"Invalid FourierHarmonicForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Invalid FourierHarmonicConfig payload: {raw_cfg!r}")
        return FourierHarmonicForecaster(config=FourierHarmonicConfig.from_dict(raw_cfg))


def _build_fourier_harmonic(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return FourierHarmonicForecaster()
    return FourierHarmonicForecaster(None, **params)


REGISTRATION = DirectForecasterRegistration(
    spec=FourierHarmonicForecaster().spec,
    factory=_build_fourier_harmonic,
    codecs=(FourierHarmonicCodec(),),
)
