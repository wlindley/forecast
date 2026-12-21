from __future__ import annotations

from bisect import bisect_left, bisect_right
from operator import attrgetter

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster
from forecasting.baselines.diurnal_ratio import CausalPointResiduals, DiurnalRatioForecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.models import ForecastContext, ForecastRequest, HistorySpec, SeriesHistory

_GET_TS = attrgetter("timestamp_utc")


def _slice_series_history(history: SeriesHistory, as_of_utc: int, lookback_seconds: int) -> SeriesHistory:
    start_utc = (
        max(history.start_utc, as_of_utc + INTERVAL_SECONDS - lookback_seconds)
        if lookback_seconds > 0
        else as_of_utc + INTERVAL_SECONDS
    )
    lo = bisect_left(history.points, start_utc, key=_GET_TS)
    hi = bisect_right(history.points, as_of_utc, lo=lo, key=_GET_TS)
    covs = tuple(
        (name, pts[bisect_left(pts, start_utc, key=_GET_TS) : bisect_right(pts, as_of_utc, key=_GET_TS)])
        for name, pts in history.covariates
    )
    return SeriesHistory(history.series, min(start_utc, as_of_utc + INTERVAL_SECONDS), as_of_utc, history.points[lo:hi], covs)


def _slice_context(context: ForecastContext, as_of_utc: int, history_spec: HistorySpec) -> ForecastContext:
    target = _slice_series_history(context.target, as_of_utc, history_spec.lookback_seconds)
    child_lb = history_spec.effective_children_lookback_seconds
    children = tuple(_slice_series_history(c, as_of_utc, child_lb) for c in context.children) if context.children else ()
    return ForecastContext(
        context.series, as_of_utc, context.timezone, target, children, context.cohort_size,
        normalize_by_active_entities=context.normalize_by_active_entities,
    )


def _persistence_causal_residuals(
    base: PersistenceForecaster, context: ForecastContext, request: ForecastRequest,
    lookback_seconds: int, stride_seconds: int,
) -> CausalPointResiduals | None:
    latest = context.target.latest_valid
    if latest is None or latest.load_kw is None or (request.origin_utc - latest.timestamp_utc) > base.max_staleness_seconds:
        return None
    valid = [p for p in context.target.points if p.load_kw is not None]
    if not valid:
        return None
    ts_start = valid[0].timestamp_utc
    n_steps = (context.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    dense_y = np.full(n_steps, np.nan, dtype=np.float64)
    for pt in valid:
        assert pt.load_kw is not None
        dense_y[(pt.timestamp_utc - ts_start) // INTERVAL_SECONDS] = pt.load_kw
    last_valid = np.maximum.accumulate(np.where(~np.isnan(dense_y), np.arange(n_steps, dtype=np.int32), -1))
    h_steps, stride_steps = request.horizon_seconds // INTERVAL_SECONDS, stride_seconds // INTERVAL_SECONDS
    s_max = (n_steps - 1) - h_steps
    if s_max < 0:
        return CausalPointResiduals(latest.load_kw, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1.0)
    count = min(lookback_seconds // stride_seconds, s_max // stride_steps + 1)
    s_idx = (s_max - np.arange(count, dtype=np.int32) * stride_steps)[::-1]
    lv = last_valid[s_idx]
    keep = (~np.isnan(dense_y[s_idx + h_steps])) & (lv >= 0) & ((s_idx - lv) * INTERVAL_SECONDS <= base.max_staleness_seconds)
    t_idx = s_idx[keep] + h_steps
    return CausalPointResiduals(
        latest.load_kw, ts_start + t_idx.astype(np.int64) * INTERVAL_SECONDS, dense_y[t_idx] - dense_y[lv[keep]], 1.0
    )


def _generic_causal_residuals(
    base: Forecaster, context: ForecastContext, request: ForecastRequest,
    lookback_seconds: int, stride_seconds: int,
) -> CausalPointResiduals | None:
    base_fc = base.predict(context, ForecastRequest(request.origin_utc, request.horizon_seconds, 0.5))
    if base_fc is None:
        return None
    load_by_ts = {pt.timestamp_utc: pt.load_kw for pt in context.target.points if pt.load_kw is not None}
    s_max = context.as_of_utc - request.horizon_seconds
    if not load_by_ts or s_max < context.target.start_utc:
        return CausalPointResiduals(base_fc.predicted_kw, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1.0)
    max_origins = lookback_seconds // stride_seconds
    count = min(max_origins, (s_max - context.target.start_utc) // stride_seconds + 1)
    origins = [s_max - k * stride_seconds for k in range(count - 1, -1, -1)]
    t_list: list[int] = []
    r_list: list[float] = []
    for s_utc in origins:
        t_utc = s_utc + request.horizon_seconds
        actual = load_by_ts.get(t_utc)
        if actual is None:
            continue
        sub_ctx = _slice_context(context, s_utc, base.spec.history)
        sub_fc = base.predict(sub_ctx, ForecastRequest(s_utc, request.horizon_seconds, 0.5))
        if sub_fc is not None:
            t_list.append(t_utc)
            r_list.append(actual - sub_fc.predicted_kw)
    return CausalPointResiduals(
        base_fc.predicted_kw, np.asarray(t_list, dtype=np.int64), np.asarray(r_list, dtype=np.float64), 1.0
    )


def collect_causal_residuals(
    base: Forecaster, context: ForecastContext, request: ForecastRequest,
    lookback_seconds: int, stride_seconds: int,
) -> CausalPointResiduals | None:
    if isinstance(base, DiurnalRatioForecaster):
        return base.evaluate_causal_point_residuals(context, request, lookback_seconds, stride_seconds)
    if isinstance(base, PersistenceForecaster):
        return _persistence_causal_residuals(base, context, request, lookback_seconds, stride_seconds)
    return _generic_causal_residuals(base, context, request, lookback_seconds, stride_seconds)
