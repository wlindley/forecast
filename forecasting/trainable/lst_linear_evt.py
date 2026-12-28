from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float, require_pos_int
from forecasting.base import (
    Forecaster,
    ForecasterCodec,
    TrainableForecaster,
    TrainableForecasterRegistration,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.models import (
    ArtifactManifest,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)
from forecasting.trainable._features import NUM_FEATURES, build_direct_dataset, build_feature_vector
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    deserialize_series_tails,
    fit_per_series_tails,
    make_time_blocked_folds,
    predict_tail_quantile,
    select_series_tail,
    serialize_series_tails,
)
from forecasting.trainable._series import (
    build_diurnal_profile,
    compute_series_robust_scale,
    extract_series_grid,
    local_time_features,
)

LST_LINEAR_MODEL_NAME = "lst_linear_evt"
LST_LINEAR_MODEL_VERSION = "1"
LST_LINEAR_FORMAT_VERSION = "1"
_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class LstLinearEvtConfig:

    train_lookback_seconds: int = 60 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3_600
    ridge_alpha: float = 10.0
    scale_ridge_alpha: float = 25.0
    oof_folds: int = 3
    min_train_rows: int = 24
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        ra = require_finite_float(self.ridge_alpha, "ridge_alpha")
        sa = require_finite_float(self.scale_ridge_alpha, "scale_ridge_alpha")
        if ra <= 0.0 or sa <= 0.0:
            raise ValueError("ridge alphas must be > 0")
        require_pos_int(self.oof_folds, "oof_folds")
        require_pos_int(self.min_train_rows, "min_train_rows")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")
        object.__setattr__(self, "ridge_alpha", ra)
        object.__setattr__(self, "scale_ridge_alpha", sa)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LstLinearEvtConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid LstLinearEvtConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


def _fit_ridge(
    x: NDArray[np.float64], y: NDArray[np.float64], alpha: float
) -> tuple[NDArray[np.float64], float]:
    n, d = x.shape
    x_aug = np.concatenate((x, np.ones((n, 1), dtype=np.float64)), axis=1)
    gram = x_aug.T @ x_aug
    reg = np.eye(d + 1, dtype=np.float64) * alpha
    reg[d, d] = 1e-6
    sol = np.linalg.solve(gram + reg, x_aug.T @ y)
    return sol[:d], float(sol[d])


def _standardize_fit(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return (x - mean) / std, mean, std


def _compute_oof_residuals(
    x_std: NDArray[np.float64], y: NDArray[np.float64], ts: NDArray[np.int64],
    n_folds: int, embargo_seconds: int, alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    folds = make_time_blocked_folds(ts, n_folds, embargo_seconds)
    oof_e: list[NDArray[np.float64]] = []
    oof_idx: list[NDArray[np.intp]] = []
    for fold in folds:
        w, b = _fit_ridge(x_std[fold.train_idx], y[fold.train_idx], alpha)
        oof_e.append(y[fold.val_idx] - (x_std[fold.val_idx] @ w + b))
        oof_idx.append(fold.val_idx)
    if not oof_e:
        w_all, b_all = _fit_ridge(x_std, y, alpha)
        return y - (x_std @ w_all + b_all), np.arange(y.size, dtype=np.intp)
    return np.concatenate(oof_e), np.concatenate(oof_idx)


class LstLinearEvtForecaster(Forecaster):

    def __init__(
        self, config: LstLinearEvtConfig, *,
        feat_mean: NDArray[np.float64], feat_std: NDArray[np.float64],
        loc_weights: NDArray[np.float64], loc_bias: float,
        scale_weights: NDArray[np.float64], scale_bias: float, scale_floor: float,
        tail: EvtConformalTail, series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
    ) -> None:
        self._config = config
        self._feat_mean, self._feat_std = np.asarray(feat_mean, dtype=np.float64), np.asarray(feat_std, dtype=np.float64)
        self._loc_weights, self._loc_bias = np.asarray(loc_weights, dtype=np.float64), require_finite_float(loc_bias, "loc_bias")
        self._scale_weights = np.asarray(scale_weights, dtype=np.float64)
        self._scale_bias = require_finite_float(scale_bias, "scale_bias")
        self._scale_floor = max(require_finite_float(scale_floor, "scale_floor"), 1e-4)
        self._tail, self._series_tails, self._is_cold_start = tail, dict(series_tails or {}), is_cold_start
        self._spec = ForecasterSpec(
            name=LST_LINEAR_MODEL_NAME, version=LST_LINEAR_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Location-Scale-Tail Ridge forecaster with per-series EVT-conformal upper tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "feat_mean": self._feat_mean.tolist(),
            "feat_std": self._feat_std.tolist(),
            "loc_weights": self._loc_weights.tolist(),
            "loc_bias": self._loc_bias,
            "scale_weights": self._scale_weights.tolist(),
            "scale_bias": self._scale_bias,
            "scale_floor": self._scale_floor,
            "tail": self._tail.to_dict(),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        grid = extract_series_grid(
            context, self._config.predict_lookback_seconds, self._config.normalize_by_active_entities
        )
        if grid.latest_ts is None or grid.latest_val is None:
            return None
        staleness = request.origin_utc - grid.latest_ts
        if staleness > self._config.max_staleness_seconds:
            return None
        tz = ZoneInfo(context.timezone)
        lt = local_time_features(grid.timestamps_utc, tz)
        profile = build_diurnal_profile(lt.tod_slots, lt.is_weekend, grid.values)
        r_scale = compute_series_robust_scale(grid.values)
        idx = int(np.flatnonzero(np.isfinite(grid.values))[-1])
        row, baseline = build_feature_vector(
            grid.values, idx, request.origin_utc, request.horizon_seconds, tz, profile, r_scale
        )
        x_std = (row - self._feat_mean) / self._feat_std
        mu_norm = float(np.dot(x_std, self._loc_weights)) + self._loc_bias
        sig_norm = max(float(np.dot(x_std, self._scale_weights)) + self._scale_bias, self._scale_floor)
        tail = select_series_tail(context.series.canonical_id, self._series_tails, self._tail)
        pred_kw = (baseline + (mu_norm + sig_norm * predict_tail_quantile(tail, request.target_quantile)) * r_scale) * grid.scale
        meta = (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version, meta,
        )


def _cold_start_lst_linear(config: LstLinearEvtConfig) -> LstLinearEvtForecaster:
    zeros, ones = np.zeros(NUM_FEATURES, dtype=np.float64), np.ones(NUM_FEATURES, dtype=np.float64)
    return LstLinearEvtForecaster(
        config, feat_mean=zeros, feat_std=ones, loc_weights=zeros, loc_bias=0.0,
        scale_weights=zeros, scale_bias=1.0, scale_floor=0.05,
        tail=cold_start_tail(1.0), is_cold_start=True,
    )


class LstLinearEvtTrainable(TrainableForecaster):

    def __init__(self, config: LstLinearEvtConfig | None = None, **overrides: object) -> None:
        base = LstLinearEvtConfig() if config is None else config
        self._config = LstLinearEvtConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=LST_LINEAR_MODEL_NAME,
            version=LST_LINEAR_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Location-Scale-Tail Ridge forecaster with per-series EVT-conformal upper tail.",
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
        ds = build_direct_dataset(
            contexts, horizon_seconds=horizon_seconds, lookback_seconds=self._config.train_lookback_seconds,
            normalize_by_active_entities=self._config.normalize_by_active_entities,
        )
        if ds.targets.size < self._config.min_train_rows:
            return _cold_start_lst_linear(self._config)
        x_std, mean, std = _standardize_fit(ds.features)
        loc_w, loc_b = _fit_ridge(x_std, ds.targets, self._config.ridge_alpha)
        oof_e, oof_idx = _compute_oof_residuals(
            x_std, ds.targets, ds.timestamps_utc, self._config.oof_folds, horizon_seconds, self._config.ridge_alpha
        )
        pos_e = np.maximum(oof_e, 0.0) * math.sqrt(2.0 * math.pi)
        scale_floor = max(0.05 * max(float(np.mean(pos_e)), float(np.std(oof_e)), 1e-4), 1e-4)
        sc_w, sc_b = _fit_ridge(x_std[oof_idx], pos_e, self._config.scale_ridge_alpha)
        pred_sc = np.maximum(x_std[oof_idx] @ sc_w + sc_b, scale_floor)
        sids = [contexts[int(i)].series.canonical_id for i in ds.series_indices[oof_idx]]
        global_tail, series_tails = fit_per_series_tails(
            oof_e / pred_sc, ds.timestamps_utc[oof_idx], sids, cluster_gap_seconds=horizon_seconds
        )
        return LstLinearEvtForecaster(
            self._config, feat_mean=mean, feat_std=std, loc_weights=loc_w, loc_bias=loc_b,
            scale_weights=sc_w, scale_bias=sc_b, scale_floor=scale_floor,
            tail=global_tail, series_tails=series_tails, is_cold_start=False,
        )


class LstLinearEvtCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return LST_LINEAR_MODEL_NAME

    @property
    def model_version(self) -> str:
        return LST_LINEAR_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return LST_LINEAR_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, LstLinearEvtForecaster):
            raise TypeError(f"Expected LstLinearEvtForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> LstLinearEvtForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid LstLinearEvtForecaster payload")
        return LstLinearEvtForecaster(
            config=LstLinearEvtConfig.from_dict(data["config"]),
            feat_mean=np.asarray(data["feat_mean"], dtype=np.float64),
            feat_std=np.asarray(data["feat_std"], dtype=np.float64),
            loc_weights=np.asarray(data["loc_weights"], dtype=np.float64),
            loc_bias=require_finite_float(data["loc_bias"], "loc_bias"),
            scale_weights=np.asarray(data["scale_weights"], dtype=np.float64),
            scale_bias=require_finite_float(data["scale_bias"], "scale_bias"),
            scale_floor=require_finite_float(data["scale_floor"], "scale_floor"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            series_tails=deserialize_series_tails(data.get("series_tails")),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_lst_linear(params: Mapping[str, object]) -> TrainableForecaster:
    return LstLinearEvtTrainable(None, **params) if params else LstLinearEvtTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=LstLinearEvtTrainable().spec,
    factory=_build_lst_linear,
    codecs=(LstLinearEvtCodec(),),
)
