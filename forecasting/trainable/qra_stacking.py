from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from forecast_common.validation import require_finite_float, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    Forecaster,
    ForecasterCodec,
    TrainableForecaster,
    TrainableForecasterRegistration,
    history_window_bounds,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines.diurnal_ratio import DiurnalRatioForecaster
from forecasting.baselines.fixed_kalman_seasonal import FixedKalmanSeasonalForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalForecaster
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
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    decode_v1_json,
    decode_versioned_json,
    deserialize_series_tails,
    encode_versioned_json,
    fit_family_conformal_tails,
    predict_tail_quantile,
    select_series_tail,
    serialize_series_tails,
)
from forecasting.trainable._series import (
    SLOTS_PER_DAY,
    DenseSeriesGrid,
    compute_series_robust_scale,
    extract_series_grid,
)

QRA_STACKING_MODEL_NAME = "qra_stacking"
QRA_STACKING_MODEL_VERSION = "2"
QRA_STACKING_FORMAT_VERSION = "2"
_QRA_STACKING_V1_VERSION = "1"
DEFAULT_QRA_MEMBERS: tuple[str, ...] = (
    "diurnal_ratio",
    "ramp_blended_seasonal",
    "fixed_kalman_seasonal",
)
_SECONDS_PER_DAY = 86_400
_MIN_HISTORY_STEPS = 7 * SLOTS_PER_DAY


@dataclass(frozen=True)
class QraStackingConfig:

    members: tuple[str, ...] = DEFAULT_QRA_MEMBERS
    train_lookback_seconds: int = 120 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 35 * _SECONDS_PER_DAY
    eval_origins: int = 96
    anchor_quantile: float = 0.95
    l2_penalty: float = 0.05
    min_eval_rows: int = 12
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        m_tuple = tuple(self.members)
        if not m_tuple or any(not isinstance(m, str) or not m.strip() for m in m_tuple):
            raise ValueError("members must be a non-empty tuple of model names")
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        require_pos_int(self.eval_origins, "eval_origins")
        require_pos_int(self.min_eval_rows, "min_eval_rows")
        aq = require_finite_float(self.anchor_quantile, "anchor_quantile")
        l2 = require_finite_float(self.l2_penalty, "l2_penalty")
        if not (0.5 <= aq <= 0.99) or l2 < 0.0:
            raise ValueError("Invalid anchor_quantile or l2_penalty")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")
        object.__setattr__(self, "members", m_tuple)
        object.__setattr__(self, "anchor_quantile", aq)
        object.__setattr__(self, "l2_penalty", l2)

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {f.name: getattr(self, f.name) for f in fields(self)}
        data["members"] = list(self.members)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> QraStackingConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid QraStackingConfig keys: {sorted(data)}")
        norm = dict(data)
        raw_m = norm["members"]
        if not isinstance(raw_m, (list, tuple)):
            raise ValueError("members must be a list or tuple")
        norm["members"] = tuple(raw_m)
        return cls(**norm)  # type: ignore[arg-type]


def _default_member_instance(name: str) -> Forecaster:
    if name == "diurnal_ratio":
        return DiurnalRatioForecaster()
    if name == "ramp_blended_seasonal":
        return RampBlendedSeasonalForecaster()
    if name == "fixed_kalman_seasonal":
        return FixedKalmanSeasonalForecaster()
    raise ValueError(f"Unsupported built-in QRA member: {name!r}")


def _resolve_members(
    names: tuple[str, ...], injected: Sequence[Forecaster] | None
) -> tuple[Forecaster, ...]:
    if injected is not None:
        if len(injected) != len(names):
            raise ValueError("member_forecasters length must match members")
        return tuple(injected)
    return tuple(_default_member_instance(n) for n in names)


def _slice_context(
    context: ForecastContext, pts_ts: Sequence[int], as_of_utc: int, lookback_seconds: int
) -> ForecastContext:
    win_start, _ = history_window_bounds(as_of_utc, lookback_seconds)
    left = bisect_left(pts_ts, win_start)
    right = bisect_right(pts_ts, as_of_utc)
    pts = context.target.points[left:right]
    start_utc = pts[0].timestamp_utc if pts else min(as_of_utc, max(context.target.start_utc, win_start))
    hist = SeriesHistory(context.series, start_utc, as_of_utc, pts)
    return ForecastContext(
        context.series, as_of_utc, context.timezone, hist,
        normalize_by_active_entities=context.normalize_by_active_entities,
    )


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - float(np.max(logits))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _smoothed_pinball(err: NDArray[np.float64], tau: float, eps: float = 0.05) -> float:
    return float(np.mean(tau * err + eps * np.logaddexp(0.0, -err / eps)))


def _combine_predictions(
    safe_pred: NDArray[np.float64], valid: NDArray[np.bool_], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    masked_w = np.where(valid, weights[None, :], 0.0)
    w_sum = np.maximum(np.sum(masked_w, axis=1), 1e-12)
    return np.sum(masked_w * safe_pred, axis=1) / w_sum


def _fit_qra_weights(
    pred_mat: NDArray[np.float64], actuals: NDArray[np.float64], tau: float, l2_penalty: float
) -> tuple[NDArray[np.float64], float]:
    n_members = pred_mat.shape[1]
    uniform = np.full(n_members, 1.0 / float(n_members), dtype=np.float64)
    valid = np.isfinite(pred_mat)
    safe_pred = np.where(valid, pred_mat, 0.0)

    def _obj(params: NDArray[np.float64]) -> float:
        w = _softmax(params[:n_members])
        bias = float(params[n_members])
        err = actuals - (_combine_predictions(safe_pred, valid, w) + bias)
        return _smoothed_pinball(err, tau) + l2_penalty * float(np.sum((w - uniform) ** 2)) + 0.01 * bias * bias

    res = minimize(_obj, np.zeros(n_members + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 80})
    return _softmax(res.x[:n_members]), float(res.x[n_members])


def _causal_entity_scales(grid: DenseSeriesGrid) -> NDArray[np.float64]:
    if not grid.use_norm:
        return np.ones(grid.values.size, dtype=np.float64)
    idx = np.arange(grid.active_entities.size, dtype=np.intp)
    last_valid = np.maximum.accumulate(np.where(grid.active_entities > 0, idx, -1))
    safe = np.maximum(last_valid, 0)
    return np.where(last_valid >= 0, grid.active_entities[safe].astype(np.float64), 1.0)


def _eval_oof_origin(
    ctx: ForecastContext, pts_ts: Sequence[int], grid: DenseSeriesGrid, ent_scales: NDArray[np.float64],
    members: tuple[Forecaster, ...], idx: int, h_steps: int, horizon_seconds: int, anchor_quantile: float,
) -> tuple[list[float], float, int] | None:
    fut_ent = int(grid.active_entities[idx + h_steps])
    fut_scale = float(fut_ent) if (grid.use_norm and fut_ent > 0) else float(ent_scales[idx])
    fut = float(grid.values[idx + h_steps]) * fut_scale
    if not math.isfinite(fut):
        return None
    origin_ts = int(grid.timestamps_utc[idx])
    req = ForecastRequest(origin_ts, horizon_seconds, anchor_quantile)
    preds = [m.predict(_slice_context(ctx, pts_ts, origin_ts, m.spec.history.lookback_seconds), req) for m in members]
    if all(p is None for p in preds):
        return None
    r_scale = max(compute_series_robust_scale(grid.values[: idx + 1]) * float(ent_scales[idx]), 1e-4)
    return [math.nan if p is None else p.predicted_kw / r_scale for p in preds], fut / r_scale, origin_ts


def _collect_series_oof(
    ctx: ForecastContext, members: tuple[Forecaster, ...], h_steps: int, horizon_seconds: int,
    per_ctx: int, config: QraStackingConfig,
    rows: list[list[float]], acts: list[float], ts_list: list[int], sids: list[str],
) -> None:
    grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
    lo = min(_MIN_HISTORY_STEPS, max(24, grid.values.size // 3))
    hi = grid.values.size - h_steps - 1
    if hi < lo:
        return
    pts_ts = [p.timestamp_utc for p in ctx.target.points]
    ent_scales = _causal_entity_scales(grid)
    sid = ctx.series.canonical_id
    for idx in np.unique(np.linspace(lo, hi, num=min(per_ctx, hi - lo + 1), dtype=np.intp)):
        item = _eval_oof_origin(
            ctx, pts_ts, grid, ent_scales, members, int(idx), h_steps, horizon_seconds, config.anchor_quantile
        )
        if item is not None:
            row, act, origin_ts = item
            rows.append(row)
            acts.append(act)
            ts_list.append(origin_ts + horizon_seconds)
            sids.append(sid)


def _collect_member_oof(
    contexts: Sequence[ForecastContext], members: tuple[Forecaster, ...],
    horizon_seconds: int, config: QraStackingConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], list[str]]:
    h_steps = max(1, horizon_seconds // INTERVAL_SECONDS)
    per_ctx = max(6, config.eval_origins // max(len(contexts), 1))
    rows: list[list[float]] = []
    acts: list[float] = []
    ts_list: list[int] = []
    sids: list[str] = []
    for ctx in contexts:
        _collect_series_oof(ctx, members, h_steps, horizon_seconds, per_ctx, config, rows, acts, ts_list, sids)
    if not rows:
        return np.empty((0, len(members)), dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64), []
    return np.asarray(rows, dtype=np.float64), np.asarray(acts, dtype=np.float64), np.asarray(ts_list, dtype=np.int64), sids


class QraStackingForecaster(Forecaster):

    def __init__(
        self,
        config: QraStackingConfig,
        *,
        weights: NDArray[np.float64],
        bias: float,
        tail: EvtConformalTail,
        family_tails: Mapping[str, EvtConformalTail] | None = None,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
        member_forecasters: Sequence[Forecaster] | None = None,
        model_version: str = QRA_STACKING_MODEL_VERSION,
    ) -> None:
        self._config = config
        self._weights = np.asarray(weights, dtype=np.float64)
        self._bias = require_finite_float(bias, "bias")
        self._tail = tail
        self._family_tails = dict(family_tails or {})
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._members = _resolve_members(config.members, member_forecasters)
        max_lb = max([config.predict_lookback_seconds, *(m.spec.history.lookback_seconds for m in self._members)])
        self._spec = ForecasterSpec(
            name=QRA_STACKING_MODEL_NAME,
            version=model_version,
            history=HistorySpec(lookback_seconds=max_lb),
            description="Quantile Regression Averaging stacker with family-scoped ExtremeConformal upper tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def tail(self) -> EvtConformalTail:
        return self._tail

    @property
    def family_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._family_tails

    @property
    def series_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._series_tails

    def to_v1_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "weights": self._weights.tolist(),
            "bias": self._bias,
            "tail": self._tail.to_dict(),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def to_payload(self) -> dict[str, object]:
        return {
            **self.to_v1_payload(),
            "family_tails": serialize_series_tails(self._family_tails),
        }

    def _combine_members(self, context: ForecastContext, request: ForecastRequest) -> tuple[float, int] | None:
        req_anchor = ForecastRequest(request.origin_utc, request.horizon_seconds, self._config.anchor_quantile)
        valid_preds: list[float] = []
        valid_w: list[float] = []
        for member, w in zip(self._members, self._weights, strict=True):
            fc = member.predict(context, req_anchor)
            if fc is not None:
                valid_preds.append(fc.predicted_kw)
                valid_w.append(float(w))
        if not valid_preds:
            return None
        w_arr = np.asarray(valid_w, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        w_norm = w_arr / w_sum if w_sum > 0.0 else np.full(w_arr.size, 1.0 / float(w_arr.size))
        return float(np.dot(w_norm, np.asarray(valid_preds, dtype=np.float64))), len(valid_preds)

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        combined = self._combine_members(context, request)
        if combined is None:
            return None
        combo, active_count = combined
        grid = extract_series_grid(
            context, self._config.predict_lookback_seconds, self._config.normalize_by_active_entities
        )
        r_scale = max(compute_series_robust_scale(grid.values) * grid.scale, 1e-4)
        tail = select_series_tail(
            context.series.canonical_id, self._series_tails, self._tail, family_tails=self._family_tails
        )
        target_hour = datetime.fromtimestamp(request.target_utc, ZoneInfo(context.timezone)).hour
        tail_q = predict_tail_quantile(tail, request.target_quantile, local_hour=target_hour)
        pred_kw = combo + (self._bias + tail_q) * r_scale
        meta = (("cold_start", str(self._is_cold_start).lower()), ("active_members", str(active_count)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version, meta,
        )


class QraStackingTrainable(TrainableForecaster):

    def __init__(
        self,
        config: QraStackingConfig | None = None,
        *,
        member_forecasters: Sequence[Forecaster] | None = None,
        **overrides: object,
    ) -> None:
        base = QraStackingConfig() if config is None else config
        self._config = QraStackingConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._members = _resolve_members(self._config.members, member_forecasters)
        max_lb = max([self._config.predict_lookback_seconds, *(m.spec.history.lookback_seconds for m in self._members)])
        self._spec = ForecasterSpec(
            name=QRA_STACKING_MODEL_NAME,
            version=QRA_STACKING_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=max_lb),
            description="Quantile Regression Averaging stacker with family-scoped ExtremeConformal upper tail.",
        )
        self._train_history = HistorySpec(lookback_seconds=self._config.train_lookback_seconds)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(
            training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile
        )
        pred_mat, acts, target_ts_arr, sids = _collect_member_oof(contexts, self._members, horizon_seconds, self._config)
        n_m = len(self._members)
        if acts.size < self._config.min_eval_rows:
            uniform = np.full(n_m, 1.0 / float(n_m), dtype=np.float64)
            return QraStackingForecaster(
                self._config, weights=uniform, bias=0.0, tail=cold_start_tail(0.25, n_eff=1.0),
                is_cold_start=True, member_forecasters=self._members,
            )
        weights, bias = _fit_qra_weights(pred_mat, acts, self._config.anchor_quantile, self._config.l2_penalty)
        valid = np.isfinite(pred_mat)
        residuals = acts - (_combine_predictions(np.where(valid, pred_mat, 0.0), valid, weights) + bias)
        tz_map = {ctx.series.canonical_id: ctx.timezone for ctx in contexts}
        cal = fit_family_conformal_tails(
            residuals, target_ts_arr, sids, horizon_seconds=horizon_seconds,
            timezones=tz_map, use_tod_scaling=True, min_series_samples=8,
        )
        return QraStackingForecaster(
            self._config, weights=weights, bias=bias, tail=cal.prior_tail, family_tails=cal.family_tails,
            series_tails=cal.series_tails, is_cold_start=False, member_forecasters=self._members,
        )


def _deserialize_qra_stacking(data: Mapping[str, object], model_version: str) -> QraStackingForecaster:
    raw_cfg = data["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("Invalid QraStackingConfig payload")
    return QraStackingForecaster(
        config=QraStackingConfig.from_dict(raw_cfg),
        weights=np.asarray(data["weights"], dtype=np.float64),
        bias=require_finite_float(data["bias"], "bias"),
        tail=EvtConformalTail.from_dict(data["tail"]),  # type: ignore[arg-type]
        family_tails=deserialize_series_tails(data.get("family_tails")) if model_version == QRA_STACKING_MODEL_VERSION else {},
        series_tails=deserialize_series_tails(data.get("series_tails")),
        is_cold_start=bool(data.get("is_cold_start", False)),
        model_version=model_version,
    )


class QraStackingV1Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return QRA_STACKING_MODEL_NAME

    @property
    def model_version(self) -> str:
        return _QRA_STACKING_V1_VERSION

    @property
    def format_version(self) -> str:
        return _QRA_STACKING_V1_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, QraStackingForecaster):
            raise TypeError(f"Expected QraStackingForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.version != _QRA_STACKING_V1_VERSION:
            raise ValueError(f"QraStackingV1Codec cannot serialize version {forecaster.spec.version!r}")
        return json.dumps(forecaster.to_v1_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> QraStackingForecaster:
        data = decode_v1_json(payload, manifest.format_version, "QraStackingForecaster")
        return _deserialize_qra_stacking(data, _QRA_STACKING_V1_VERSION)


class QraStackingCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return QRA_STACKING_MODEL_NAME

    @property
    def model_version(self) -> str:
        return QRA_STACKING_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return QRA_STACKING_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, QraStackingForecaster):
            raise TypeError(f"Expected QraStackingForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.version != QRA_STACKING_MODEL_VERSION:
            raise ValueError(f"QraStackingCodec cannot serialize version {forecaster.spec.version!r}")
        return encode_versioned_json(forecaster.to_payload(), QRA_STACKING_FORMAT_VERSION)

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> QraStackingForecaster:
        data = decode_versioned_json(
            payload, manifest.format_version, QRA_STACKING_FORMAT_VERSION, "QraStackingForecaster"
        )
        return _deserialize_qra_stacking(data, QRA_STACKING_MODEL_VERSION)


def _build_qra_stacking(params: Mapping[str, object]) -> TrainableForecaster:
    return QraStackingTrainable(None, member_forecasters=None, **params) if params else QraStackingTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=QraStackingTrainable().spec,
    factory=_build_qra_stacking,
    codecs=(QraStackingV1Codec(), QraStackingCodec()),
)
