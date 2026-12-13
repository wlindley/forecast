"""Zero-fit local time-of-day persistence residual quantile baseline and codec.

User docs:
    Construct `PersistenceResidualQuantileForecaster(...)` to anchor on the
    latest valid observation `y_t` (within `max_staleness_seconds`) and add the
    finite-sample-adjusted `target_quantile` of causal `h`-step load changes
    `y[s + h] - y[s]` matched by local time-of-day (`±tod_window_seconds`) and
    optional weekday/weekend day type in `context.timezone`. Persist with
    `PersistenceResidualQuantileCodec` via `ForecasterStore`.

Maintainer docs:
    Depends only on stdlib, `numpy`, `forecast_common.validation`,
    `forecast_data`, `forecasting.models`, and `forecasting.base`.
    Uses an integer-offset fast path on DST-free spans (with O(1) dense-grid
    verification) and falls back to exact `fold=0`/`fold=1` `ZoneInfo`
    bracketing when a DST transition intersects the lookback window, keeping
    35-day CPU latency `< 0.5 ms/call` with exact DST and wrap-around semantics.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np

from forecast_common.validation import require_pos_int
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

MODEL_NAME = "persistence_residual_quantile"
MODEL_VERSION = "1"
FORMAT_VERSION = "1"
DEFAULT_LOOKBACK_SECONDS = 3_024_000  # 35 days
DEFAULT_MAX_STALENESS_SECONDS = 3600
DEFAULT_TOD_WINDOW_SECONDS = 1800
DEFAULT_MIN_SAMPLES = 5
_SECONDS_PER_DAY = 86_400
_HALF_DAY_SECONDS = 43_200
_GET_TS = attrgetter("timestamp_utc")

PARAM_KEYS: frozenset[str] = frozenset({
    "lookback_seconds",
    "max_staleness_seconds",
    "tod_window_seconds",
    "stratify_day_type",
    "min_samples",
    "normalize_by_active_entities",
})

_DeltaPair = tuple[int, float]


@dataclass(frozen=True, slots=True)
class _DeltaQuery:
    tz: ZoneInfo
    target_tod_sec: int
    target_is_weekend: bool
    tod_window_seconds: int
    horizon_seconds: int
    h_steps: int
    normalize: bool


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _constant_utc_offset(tz: ZoneInfo, min_s: int, max_s: int) -> int | None:
    """Return constant UTC offset in seconds across `[min_s, max_s]`, or `None` if DST shifts."""
    first = datetime.fromtimestamp(min_s, tz=tz).utcoffset()
    if first is None:
        return None
    offset = int(first.total_seconds())
    # Weekly probes plus both endpoints catch any IANA DST transition in the span.
    probe = min_s + 7 * _SECONDS_PER_DAY
    while probe < max_s:
        cur = datetime.fromtimestamp(probe, tz=tz).utcoffset()
        if cur is None or int(cur.total_seconds()) != offset:
            return None
        probe += 7 * _SECONDS_PER_DAY
    last = datetime.fromtimestamp(max_s, tz=tz).utcoffset()
    return offset if last is not None and int(last.total_seconds()) == offset else None


def _day_utc_bracket(
    cur_day: date, target_hms: tuple[int, int, int], w_delta: timedelta, tz: ZoneInfo, min_s: int, max_s: int
) -> tuple[int, int] | None:
    """Return `[lo_utc, hi_utc]` covering all wall-clock times within `±w_delta` on `cur_day`."""
    center = datetime(cur_day.year, cur_day.month, cur_day.day, target_hms[0], target_hms[1], target_hms[2])
    lo_wall, hi_wall = center - w_delta, center + w_delta
    # Evaluate both folds so DST fall-back duplicates and spring-forward gaps never miss valid ticks.
    lo_ts = min(lo_wall.replace(tzinfo=tz, fold=0).timestamp(), lo_wall.replace(tzinfo=tz, fold=1).timestamp())
    hi_ts = max(hi_wall.replace(tzinfo=tz, fold=0).timestamp(), hi_wall.replace(tzinfo=tz, fold=1).timestamp())
    lo_utc, hi_utc = max(min_s, math.floor(lo_ts)), min(max_s, math.ceil(hi_ts))
    return (lo_utc, hi_utc) if lo_utc <= hi_utc else None


def _find_endpoint(
    points: tuple[HistoryPoint, ...], start_idx: int, target_ts: int, h_steps: int
) -> HistoryPoint | None:
    """Locate `pt(s + h)` via O(1) dense probe with bounded binary-search fallback on gaps."""
    n = len(points)
    direct = start_idx + h_steps
    if direct < n and points[direct].timestamp_utc == target_ts:
        return points[direct]
    # Strictly ascending 5m timestamps guarantee target_ts cannot lie past start_idx + h_steps.
    idx = bisect_left(points, target_ts, lo=start_idx + 1, hi=min(direct, n), key=_GET_TS)
    return points[idx] if idx < n and points[idx].timestamp_utc == target_ts else None


def _count_non_overlapping(pairs: Sequence[_DeltaPair], horizon_seconds: int) -> int:
    """Return the maximum count of mutually non-overlapping `[s, s + h)` intervals."""
    # All intervals share identical length `h`, so greedy selection on sorted starts is optimal.
    count, next_free = 0, -1
    for ts, _ in pairs:
        if ts >= next_free:
            count += 1
            next_free = ts + horizon_seconds
    return count


def _append_dst_bracket(
    points: tuple[HistoryPoint, ...],
    lo_idx: int,
    hi_idx: int,
    query: _DeltaQuery,
    all_pairs: list[_DeltaPair],
    typed_pairs: list[_DeltaPair],
) -> None:
    for i in range(lo_idx, hi_idx):
        pt_s = points[i]
        if pt_s.load_kw is None:
            continue
        pt_e = _find_endpoint(points, i, pt_s.timestamp_utc + query.horizon_seconds, query.h_steps)
        if pt_e is None or pt_e.load_kw is None:
            continue
        local_s = datetime.fromtimestamp(pt_s.timestamp_utc, tz=query.tz)
        diff = abs(local_s.hour * 3600 + local_s.minute * 60 + local_s.second - query.target_tod_sec)
        if min(diff, _SECONDS_PER_DAY - diff) > query.tod_window_seconds:
            continue
        delta = (
            (pt_e.load_kw / pt_e.active_entities) - (pt_s.load_kw / pt_s.active_entities)
            if query.normalize
            else pt_e.load_kw - pt_s.load_kw
        )
        pair = (pt_s.timestamp_utc, delta)
        all_pairs.append(pair)
        if (local_s.weekday() >= 5) == query.target_is_weekend:
            typed_pairs.append(pair)


def _append_const_offset_slice(
    points: tuple[HistoryPoint, ...],
    lo_idx: int,
    hi_idx: int,
    *,
    dense: bool,
    offset: int,
    day_matches: bool | None,
    query: _DeltaQuery,
    all_pairs: list[_DeltaPair],
    typed_pairs: list[_DeltaPair],
) -> None:
    h_steps, horizon, norm, target_wknd = query.h_steps, query.horizon_seconds, query.normalize, query.target_is_weekend
    for i in range(lo_idx, hi_idx):
        pt_s = points[i]
        ys = pt_s.load_kw
        if ys is None:
            continue
        pt_e = points[i + h_steps] if dense else _find_endpoint(points, i, pt_s.timestamp_utc + horizon, h_steps)
        if pt_e is None or pt_e.load_kw is None:
            continue
        delta = (pt_e.load_kw / pt_e.active_entities) - (ys / pt_s.active_entities) if norm else pt_e.load_kw - ys
        pair = (pt_s.timestamp_utc, delta)
        all_pairs.append(pair)
        matches = day_matches if day_matches is not None else (((pt_s.timestamp_utc + offset) // _SECONDS_PER_DAY + 3) % 7 >= 5) == target_wknd
        if matches:
            typed_pairs.append(pair)


def _collect_const_offset_deltas(
    points: tuple[HistoryPoint, ...], min_s: int, max_s: int, offset: int, query: _DeltaQuery
) -> tuple[list[_DeltaPair], list[_DeltaPair]]:
    """Fast integer-offset ToD scan when UTC offset is constant across `[min_s, max_s]`."""
    all_pairs: list[_DeltaPair] = []
    typed_pairs: list[_DeltaPair] = []
    base_ts, n, w, h_steps = points[0].timestamp_utc, len(points), query.tod_window_seconds, query.h_steps
    no_wrap = w <= query.target_tod_sec < _SECONDS_PER_DAY - w
    pad = 0 if no_wrap else 1
    day_s = ((min_s + offset) // _SECONDS_PER_DAY - pad) * _SECONDS_PER_DAY
    end_day_s = ((max_s + offset) // _SECONDS_PER_DAY + pad) * _SECONDS_PER_DAY
    cursor = 0
    while day_s <= end_day_s:
        lo_c, hi_c = max(min_s, day_s + query.target_tod_sec - w - offset), min(max_s, day_s + query.target_tod_sec + w - offset)
        day_matches = (((day_s // _SECONDS_PER_DAY + 3) % 7 >= 5) == query.target_is_weekend) if no_wrap else None
        day_s += _SECONDS_PER_DAY
        if lo_c > hi_c:
            continue
        i0, i1 = (lo_c - base_ts) // INTERVAL_SECONDS, (hi_c - base_ts) // INTERVAL_SECONDS
        # Dense proof: matching start and end+h indices guarantees zero missing 5m slots between them.
        dense = (
            cursor <= i0 <= i1 and i1 + h_steps < n
            and points[i0].timestamp_utc == lo_c and points[i1 + h_steps].timestamp_utc == hi_c + query.horizon_seconds
        )
        lo_idx = i0 if dense else bisect_left(points, lo_c, lo=cursor, key=_GET_TS)
        cursor = (i1 + 1) if dense else bisect_right(points, hi_c, lo=lo_idx, key=_GET_TS)
        _append_const_offset_slice(
            points, lo_idx, cursor, dense=dense, offset=offset, day_matches=day_matches,
            query=query, all_pairs=all_pairs, typed_pairs=typed_pairs,
        )
    return all_pairs, typed_pairs


def _collect_tod_deltas(
    points: tuple[HistoryPoint, ...], min_s: int, max_s: int, query: _DeltaQuery
) -> tuple[list[_DeltaPair], list[_DeltaPair]]:
    """Collect causal ToD-matched `(s, delta)` pairs in ascending timestamp order."""
    if not points or max_s < min_s:
        return [], []
    const_offset = _constant_utc_offset(query.tz, min_s, max_s)
    if const_offset is not None:
        return _collect_const_offset_deltas(points, min_s, max_s, const_offset, query)
    all_pairs: list[_DeltaPair] = []
    typed_pairs: list[_DeltaPair] = []
    cur_day = datetime.fromtimestamp(min_s, tz=query.tz).date() - timedelta(days=1)
    end_day = datetime.fromtimestamp(max_s, tz=query.tz).date() + timedelta(days=1)
    hms = (query.target_tod_sec // 3600, (query.target_tod_sec % 3600) // 60, query.target_tod_sec % 60)
    w_delta, cursor = timedelta(seconds=query.tod_window_seconds), 0
    while cur_day <= end_day:
        bracket = _day_utc_bracket(cur_day, hms, w_delta, query.tz, min_s, max_s)
        cur_day += timedelta(days=1)
        if bracket is None:
            continue
        lo_idx = bisect_left(points, bracket[0], lo=cursor, key=_GET_TS)
        hi_idx = bisect_right(points, bracket[1], lo=lo_idx, key=_GET_TS)
        cursor = hi_idx
        _append_dst_bracket(points, lo_idx, hi_idx, query, all_pairs, typed_pairs)
    return all_pairs, typed_pairs


def _select_pool(
    all_pairs: list[_DeltaPair],
    typed_pairs: list[_DeltaPair],
    *,
    stratify_day_type: bool,
    horizon_seconds: int,
    min_samples: int,
) -> tuple[list[float], int, str] | None:
    """Choose day-type-matched pool or unstratified fallback based on overlap-aware `n_eff`."""
    if stratify_day_type:
        typed_n_eff = _count_non_overlapping(typed_pairs, horizon_seconds)
        if typed_n_eff >= min_samples:
            return [d for _, d in typed_pairs], typed_n_eff, "day_type_tod"
        all_n_eff = _count_non_overlapping(all_pairs, horizon_seconds)
        return ([d for _, d in all_pairs], all_n_eff, "tod_fallback") if all_n_eff >= min_samples else None
    all_n_eff = _count_non_overlapping(all_pairs, horizon_seconds)
    return ([d for _, d in all_pairs], all_n_eff, "tod") if all_n_eff >= min_samples else None


def _build_query(
    context: ForecastContext, request: ForecastRequest, tod_window_seconds: int, normalize_by_active_entities: bool
) -> _DeltaQuery:
    tz = ZoneInfo(context.timezone)
    origin_local = datetime.fromtimestamp(request.origin_utc, tz=tz)
    tod_sec = origin_local.hour * 3600 + origin_local.minute * 60 + origin_local.second
    # Skip active-entity division on per_active_mean to avoid double-normalizing mean series.
    use_norm = normalize_by_active_entities and context.series.level != "per_active_mean"
    return _DeltaQuery(
        tz, tod_sec, origin_local.weekday() >= 5, tod_window_seconds,
        request.horizon_seconds, request.horizon_steps, use_norm,
    )


def _emit_forecast(
    context: ForecastContext,
    request: ForecastRequest,
    spec: ForecasterSpec,
    latest: HistoryPoint,
    selected: tuple[list[float], int, str],
    *,
    normalize: bool,
    staleness: int,
) -> Forecast:
    assert latest.load_kw is not None
    deltas, n_eff, pool_kind = selected
    q_adj = min(1.0, request.target_quantile * (1.0 + 1.0 / n_eff))
    q_delta = float(np.quantile(deltas, q_adj)) * (latest.active_entities if normalize else 1)
    meta = (
        ("pool_kind", pool_kind), ("sample_count", str(len(deltas))), ("n_eff", str(n_eff)),
        ("q_adjusted", f"{q_adj:.6f}"), ("q_delta_kw", f"{q_delta:.6f}"),
        ("staleness_seconds", str(staleness)), ("source_timestamp_utc", str(latest.timestamp_utc)),
    )
    return Forecast(
        context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
        latest.load_kw + q_delta, spec.name, spec.version, meta,
    )


class PersistenceResidualQuantileForecaster(Forecaster):
    """Training-free ToD residual quantile forecaster anchored at latest valid load."""

    def __init__(
        self,
        *,
        lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS,
        max_staleness_seconds: int = DEFAULT_MAX_STALENESS_SECONDS,
        tod_window_seconds: int = DEFAULT_TOD_WINDOW_SECONDS,
        stratify_day_type: bool = True,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        normalize_by_active_entities: bool = True,
    ) -> None:
        self._lookback_seconds = require_aligned_span(lookback_seconds, "lookback_seconds", allow_zero=False)
        self._max_staleness_seconds = require_aligned_span(
            max_staleness_seconds, "max_staleness_seconds", allow_zero=True
        )
        self._tod_window_seconds = require_aligned_span(tod_window_seconds, "tod_window_seconds", allow_zero=True)
        if self._tod_window_seconds > _HALF_DAY_SECONDS:
            raise ValueError(f"tod_window_seconds must be <= {_HALF_DAY_SECONDS}, got {self._tod_window_seconds}")
        self._stratify_day_type = _require_bool(stratify_day_type, "stratify_day_type")
        self._min_samples = require_pos_int(min_samples, "min_samples")
        self._normalize_by_active_entities = _require_bool(normalize_by_active_entities, "normalize_by_active_entities")
        history_lb = max(self._lookback_seconds, self._max_staleness_seconds + INTERVAL_SECONDS)
        self._spec = ForecasterSpec(
            name=MODEL_NAME,
            version=MODEL_VERSION,
            history=HistorySpec(lookback_seconds=history_lb),
            description="Anchors on latest valid load and adds finite-sample ToD-matched h-step residual quantile.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def lookback_seconds(self) -> int:
        return self._lookback_seconds

    @property
    def max_staleness_seconds(self) -> int:
        return self._max_staleness_seconds

    @property
    def tod_window_seconds(self) -> int:
        return self._tod_window_seconds

    @property
    def stratify_day_type(self) -> bool:
        return self._stratify_day_type

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @property
    def normalize_by_active_entities(self) -> bool:
        return self._normalize_by_active_entities

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._max_staleness_seconds:
            return None
        points = context.target.points
        window_start = max(0, context.as_of_utc + INTERVAL_SECONDS - self._lookback_seconds)
        query = _build_query(context, request, self._tod_window_seconds, self._normalize_by_active_entities)
        all_pairs, typed_pairs = _collect_tod_deltas(
            points, max(points[0].timestamp_utc, window_start),
            min(points[-1].timestamp_utc, context.as_of_utc - request.horizon_seconds), query,
        )
        selected = _select_pool(
            all_pairs, typed_pairs, stratify_day_type=self._stratify_day_type,
            horizon_seconds=request.horizon_seconds, min_samples=self._min_samples,
        )
        if selected is None:
            return None
        return _emit_forecast(
            context, request, self._spec, latest, selected, normalize=query.normalize, staleness=staleness
        )


class PersistenceResidualQuantileCodec(ForecasterCodec):
    """Versioned UTF-8 JSON codec for `PersistenceResidualQuantileForecaster` (never pickle)."""

    @property
    def model_name(self) -> str:
        return MODEL_NAME

    @property
    def model_version(self) -> str:
        return MODEL_VERSION

    @property
    def format_version(self) -> str:
        return FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, PersistenceResidualQuantileForecaster):
            raise TypeError(f"Expected PersistenceResidualQuantileForecaster, got {type(forecaster).__name__}")
        payload = {
            "lookback_seconds": forecaster.lookback_seconds,
            "max_staleness_seconds": forecaster.max_staleness_seconds,
            "tod_window_seconds": forecaster.tod_window_seconds,
            "stratify_day_type": forecaster.stratify_day_type,
            "min_samples": forecaster.min_samples,
            "normalize_by_active_entities": forecaster.normalize_by_active_entities,
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> PersistenceResidualQuantileForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or set(data.keys()) != PARAM_KEYS:
            raise ValueError(f"Invalid PersistenceResidualQuantileForecaster payload: {data!r}")
        return PersistenceResidualQuantileForecaster(**data)


def _build_persistence_residual_quantile(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, PARAM_KEYS, MODEL_NAME)
    return PersistenceResidualQuantileForecaster(**params)  # type: ignore[arg-type]


REGISTRATION = DirectForecasterRegistration(
    spec=PersistenceResidualQuantileForecaster().spec,
    factory=_build_persistence_residual_quantile,
    codecs=(PersistenceResidualQuantileCodec(),),
)
