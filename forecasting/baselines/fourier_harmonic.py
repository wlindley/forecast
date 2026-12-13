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
_GPD_XI_MAX = 0.35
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
    use_norm = cfg.normalize_by_active_entities and context.series.level != "per_active_mean"
    extracted = _extract_values(dense[-take:], use_norm)
    if tail_pad == 0:
        raw = extracted
    else:
        raw = np.full(n, np.nan, dtype=np.float64)
        raw[:take] = extracted
    return _interpolate_window(raw, win_start, eff_weeks, anchor_idx, float(latest.active_entities) if use_norm else 1.0, cfg)


