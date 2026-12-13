"""Zero-fit seasonal time-of-day quantile baseline forecaster and versioned JSON codec.

User docs:
    Construct `SeasonalQuantileForecaster(lookback_seconds=3_628_800, slot_window=1,
    half_life_days=14.0, min_samples=10, normalize_by_active_entities=True)` to
    predict the requested target quantile directly from historical loads matching
    the target's local `(day_type, time_of_day)` slot without fitting. Persist
    with `SeasonalQuantileCodec` via `ForecasterStore` or resolve via
    `default_registry().create("seasonal_quantile", ...)`.

Maintainer docs:
    Depends only on stdlib, `forecast_common.validation`, `forecast_data`,
    `forecasting.models`, and `forecasting.base` (zero third-party dependencies).
    Requests `lookback_seconds + INTERVAL_SECONDS` in `ForecasterSpec.history`
    so points at exact age `== lookback_seconds` are always fetched. Uses local
    calendar-day iteration with O(1) dense-grid lookup (binary-search fallback)
    to keep 42-day `Pacific/Auckland` inference well below 0.5 ms/call while
    preserving exact DST gap and fold semantics.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from functools import lru_cache
import json
import math
from zoneinfo import ZoneInfo

from forecast_common.validation import (
    require_finite_float,
    require_non_neg_int,
    require_pos_int,
)
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_param_keys,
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

SEASONAL_QUANTILE_MODEL_NAME = "seasonal_quantile"
SEASONAL_QUANTILE_MODEL_VERSION = "1"
SEASONAL_QUANTILE_FORMAT_VERSION = "1"

DEFAULT_LOOKBACK_SECONDS = 42 * 86_400
DEFAULT_SLOT_WINDOW = 1
DEFAULT_HALF_LIFE_DAYS = 14.0
DEFAULT_MIN_SAMPLES = 10
DEFAULT_NORMALIZE_BY_ACTIVE_ENTITIES = True

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MAX_SLOT_WINDOW = _SLOTS_PER_DAY // 2
_CODEC_KEYS = frozenset({
    "lookback_seconds",
    "slot_window",
    "half_life_days",
    "min_samples",
    "normalize_by_active_entities",
})


def _validate_slot_window(value: object) -> int:
    window = require_non_neg_int(value, "slot_window")
    if window > _MAX_SLOT_WINDOW:
        raise ValueError(f"slot_window must be <= {_MAX_SLOT_WINDOW}, got {window!r}")
    return window


def _validate_half_life_days(value: object) -> float | None:
    if value is None:
        return None
    half_life = require_finite_float(value, "half_life_days")
    if half_life <= 0.0:
        raise ValueError(f"half_life_days must be > 0 or None, got {value!r}")
    return half_life


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _lookup_point(points: tuple[HistoryPoint, ...], ts: int, first_ts: int) -> HistoryPoint | None:
    """Locate `HistoryPoint` at `ts` using an O(1) dense-grid hint with binary-search fallback."""
    n = len(points)
    idx = (ts - first_ts) // INTERVAL_SECONDS
    if 0 <= idx < n and points[idx].timestamp_utc == ts:
        return points[idx]
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if points[mid].timestamp_utc < ts:
            lo = mid + 1
        else:
            hi = mid
    if lo < n and points[lo].timestamp_utc == ts:
        return points[lo]
    return None


def _dst_day_candidates(local_day: date, slots: tuple[int, ...], tz: ZoneInfo) -> list[int]:
    """Resolve valid UTC timestamps for `slots` on a DST transition day (handling gaps and folds)."""
    timestamps: list[int] = []
    for slot in slots:
        hour, minute = divmod(slot * 5, 60)
        seen_ts: int | None = None
        for fold in (0, 1):
            dt = datetime(local_day.year, local_day.month, local_day.day, hour, minute, tzinfo=tz, fold=fold)
            ts = int(dt.timestamp())
            if ts == seen_ts:
                continue
            rt = datetime.fromtimestamp(ts, tz=tz)
            if rt.date() == local_day and rt.hour == hour and rt.minute == minute:
                timestamps.append(ts)
                seen_ts = ts
    return timestamps


@lru_cache(maxsize=2048)
def _standard_day_base_utc(tz_name: str, day_ord: int) -> int | None:
    """Return UTC timestamp of local 00:00 if `day_ord` is a standard 24h day, else `None` (DST day)."""
    tz = ZoneInfo(tz_name)
    local_day = date.fromordinal(day_ord)
    dt_start = datetime(local_day.year, local_day.month, local_day.day, 0, 0, tzinfo=tz, fold=0)
    dt_end = datetime(local_day.year, local_day.month, local_day.day, 23, 55, tzinfo=tz, fold=1)
    if dt_start.utcoffset() == dt_end.utcoffset():
        base_ts = int(dt_start.timestamp())
        rt = datetime.fromtimestamp(base_ts, tz=tz)
        if rt.date() == local_day and rt.hour == 0 and rt.minute == 0:
            return base_ts
    return None


def _day_timestamps(tz_name: str, tz: ZoneInfo, day_ord: int, slots: tuple[int, ...]) -> tuple[int, ...]:
    base_ts = _standard_day_base_utc(tz_name, day_ord)
    if base_ts is not None:
        return tuple(base_ts + slot * INTERVAL_SECONDS for slot in slots)
    return tuple(_dst_day_candidates(date.fromordinal(day_ord), slots, tz))


def _collect_matching_points(
    points: tuple[HistoryPoint, ...],
    min_ts: int,
    max_ts: int,
    slots: tuple[int, ...],
    tz_name: str,
    tz: ZoneInfo,
    target_is_weekend: bool,
) -> tuple[list[HistoryPoint], list[HistoryPoint]]:
    """Collect valid points within `[min_ts, max_ts]` matching `slots` into `(same_day_type, all_days)`."""
    eff_min, eff_max = max(min_ts, points[0].timestamp_utc), min(max_ts, points[-1].timestamp_utc)
    if eff_min > eff_max:
        return [], []
    first_ts = points[0].timestamp_utc
    start_ord = datetime.fromtimestamp(eff_min, tz=tz).date().toordinal()
    end_ord = datetime.fromtimestamp(eff_max, tz=tz).date().toordinal()
    stratified: list[HistoryPoint] = []
    all_days: list[HistoryPoint] = []
    for day_ord in range(start_ord, end_ord + 1):
        # Ordinal 1 is Monday 0001-01-01, so (day_ord - 1) % 7 matches date.weekday() without allocating dates.
        same_type = ((day_ord - 1) % 7 >= 5) == target_is_weekend
        for ts in _day_timestamps(tz_name, tz, day_ord, slots):
            if eff_min <= ts <= eff_max:
                pt = _lookup_point(points, ts, first_ts)
                if pt is not None and pt.load_kw is not None:
                    all_days.append(pt)
                    if same_type:
                        stratified.append(pt)
    return stratified, all_days


def _compute_weights(
    pool: list[HistoryPoint],
    origin_utc: int,
    half_life_days: float | None,
) -> tuple[list[float], float]:
    """Compute recency weights and Kish effective sample size `n_eff`."""
    if half_life_days is None:
        n = len(pool)
        return [1.0] * n, float(n)
    ages_days = [(origin_utc - pt.timestamp_utc) / _SECONDS_PER_DAY for pt in pool]
    # Shift by min age so the newest observation has weight 1.0 (invariant for normalized weights and n_eff,
    # while preventing floating-point underflow for very small half_life_days).
    min_age = min(ages_days)
    weights = [math.pow(2.0, -(age - min_age) / half_life_days) for age in ages_days]
    sum_w = math.fsum(weights)
    sum_w2 = math.fsum(w * w for w in weights)
    return weights, (sum_w * sum_w) / sum_w2


def _weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    """Compute conservative right-continuous weighted empirical quantile (inverted CDF)."""
    ordered = sorted(zip(values, weights))
    if q >= 1.0:
        return ordered[-1][0]
    threshold = q * math.fsum(weights)
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def _predict_scaled_quantile(
    pool: list[HistoryPoint],
    weights: list[float],
    q_adj: float,
    context: ForecastContext,
    normalize_by_active_entities: bool,
) -> tuple[float, int | None]:
    """Compute weighted quantile, optionally normalized and rescaled by latest `active_entities`."""
    if not normalize_by_active_entities:
        values = [pt.load_kw for pt in pool if pt.load_kw is not None]
        return _weighted_quantile(values, weights, q_adj), None
    latest = context.target.latest_valid
    assert latest is not None
    values = [pt.load_kw / pt.active_entities for pt in pool if pt.load_kw is not None]
    return _weighted_quantile(values, weights, q_adj) * latest.active_entities, latest.active_entities


def _build_metadata(
    target_is_weekend: bool,
    target_slot: int,
    pool_size: int,
    n_eff: float,
    q_adj: float,
    used_fallback: bool,
    scale_entities: int | None,
) -> tuple[tuple[str, str], ...]:
    return (
        ("day_type", "weekend" if target_is_weekend else "weekday"),
        ("target_slot", str(target_slot)),
        ("pool_size", str(pool_size)),
        ("n_eff", f"{n_eff:.6f}"),
        ("q_adjusted", f"{q_adj:.6f}"),
        ("used_fallback", "true" if used_fallback else "false"),
        ("scale_active_entities", str(scale_entities) if scale_entities is not None else "none"),
    )


class SeasonalQuantileForecaster(Forecaster):
    """Zero-fit baseline predicting a weighted finite-sample quantile from matching local TOD slots."""

    def __init__(
        self,
        lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS,
        slot_window: int = DEFAULT_SLOT_WINDOW,
        half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        normalize_by_active_entities: bool = DEFAULT_NORMALIZE_BY_ACTIVE_ENTITIES,
    ) -> None:
        self._lookback_seconds = require_aligned_span(lookback_seconds, "lookback_seconds", allow_zero=False)
        self._slot_window = _validate_slot_window(slot_window)
        self._half_life_days = _validate_half_life_days(half_life_days)
        self._min_samples = require_pos_int(min_samples, "min_samples")
        self._normalize_by_active_entities = _validate_bool(
            normalize_by_active_entities, "normalize_by_active_entities"
        )
        # Include the origin slot itself so a point at exact age == lookback_seconds is always in-window.
        self._spec = ForecasterSpec(
            name=SEASONAL_QUANTILE_MODEL_NAME,
            version=SEASONAL_QUANTILE_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._lookback_seconds + INTERVAL_SECONDS),
            description=(
                "Zero-fit baseline predicting a recency-weighted finite-sample quantile from "
                "matching local time-of-day and day-type history."
            ),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def lookback_seconds(self) -> int:
        return self._lookback_seconds

    @property
    def slot_window(self) -> int:
        return self._slot_window

    @property
    def half_life_days(self) -> float | None:
        return self._half_life_days

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @property
    def normalize_by_active_entities(self) -> bool:
        return self._normalize_by_active_entities

    def _select_pool(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        slots: tuple[int, ...],
        tz: ZoneInfo,
        target_is_weekend: bool,
    ) -> tuple[list[HistoryPoint], bool] | None:
        points = context.target.points
        if not points:
            return None
        min_ts = max(0, request.origin_utc - self._lookback_seconds)
        stratified, all_days = _collect_matching_points(
            points, min_ts, context.as_of_utc, slots, context.timezone, tz, target_is_weekend
        )
        if len(stratified) >= self._min_samples:
            return stratified, False
        if len(all_days) >= self._min_samples:
            return all_days, True
        return None

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        tz = ZoneInfo(context.timezone)
        target_local = datetime.fromtimestamp(request.target_utc, tz=tz)
        target_is_weekend = target_local.weekday() >= 5
        target_slot = target_local.hour * 12 + target_local.minute // 5
        slots = tuple(
            sorted({(target_slot + d) % _SLOTS_PER_DAY for d in range(-self._slot_window, self._slot_window + 1)})
        )
        selected = self._select_pool(context, request, slots, tz, target_is_weekend)
        if selected is None:
            return None
        pool, used_fallback = selected
        weights, n_eff = _compute_weights(pool, request.origin_utc, self._half_life_days)
        q_adj = min(1.0, request.target_quantile * (1.0 + 1.0 / n_eff))
        predicted_kw, scale_entities = _predict_scaled_quantile(
            pool, weights, q_adj, context, self._normalize_by_active_entities
        )
        return Forecast(
            series=context.series,
            origin_utc=request.origin_utc,
            horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile,
            predicted_kw=predicted_kw,
            model_name=self._spec.name,
            model_version=self._spec.version,
            metadata=_build_metadata(
                target_is_weekend, target_slot, len(pool), n_eff, q_adj, used_fallback, scale_entities
            ),
        )


class SeasonalQuantileCodec(ForecasterCodec):
    """Versioned UTF-8 JSON codec for `SeasonalQuantileForecaster` (never pickle)."""

    @property
    def model_name(self) -> str:
        return SEASONAL_QUANTILE_MODEL_NAME

    @property
    def model_version(self) -> str:
        return SEASONAL_QUANTILE_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return SEASONAL_QUANTILE_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, SeasonalQuantileForecaster):
            raise TypeError(f"Expected SeasonalQuantileForecaster, got {type(forecaster).__name__}")
        payload = {
            "lookback_seconds": forecaster.lookback_seconds,
            "slot_window": forecaster.slot_window,
            "half_life_days": forecaster.half_life_days,
            "min_samples": forecaster.min_samples,
            "normalize_by_active_entities": forecaster.normalize_by_active_entities,
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> SeasonalQuantileForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or set(data) != _CODEC_KEYS:
            raise ValueError(f"Invalid SeasonalQuantileForecaster payload: {data!r}")
        return SeasonalQuantileForecaster(
            lookback_seconds=data["lookback_seconds"],
            slot_window=data["slot_window"],
            half_life_days=data["half_life_days"],
            min_samples=data["min_samples"],
            normalize_by_active_entities=data["normalize_by_active_entities"],
        )


def _build_seasonal_quantile(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, _CODEC_KEYS, SEASONAL_QUANTILE_MODEL_NAME)
    return SeasonalQuantileForecaster(**params)  # type: ignore[arg-type]


REGISTRATION = DirectForecasterRegistration(
    spec=SeasonalQuantileForecaster().spec,
    factory=_build_seasonal_quantile,
    codecs=(SeasonalQuantileCodec(),),
)
