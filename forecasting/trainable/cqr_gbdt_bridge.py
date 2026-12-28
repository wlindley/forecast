from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
from typing import Any
from zoneinfo import ZoneInfo

import lightgbm as lgb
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
from forecasting.trainable._features import build_direct_dataset, build_feature_vector
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    deserialize_series_tails,
    fit_per_series_tails,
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

CQR_GBDT_MODEL_NAME = "cqr_gbdt_bridge"
CQR_GBDT_MODEL_VERSION = "1"
CQR_GBDT_FORMAT_VERSION = "1"
_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class CqrGbdtBridgeConfig:

    train_lookback_seconds: int = 60 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3_600
    upper_anchor_quantile: float = 0.92
    cal_fraction: float = 0.25
    num_boost_round: int = 80
    num_leaves: int = 15
    min_data_in_leaf: int = 20
    learning_rate: float = 0.08
    num_threads: int = 2
    min_train_rows: int = 48
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        uaq = require_finite_float(self.upper_anchor_quantile, "upper_anchor_quantile")
        cf = require_finite_float(self.cal_fraction, "cal_fraction")
        lr = require_finite_float(self.learning_rate, "learning_rate")
        if not (0.55 <= uaq <= 0.98) or not (0.1 <= cf <= 0.5) or not (0.0 < lr <= 1.0):
            raise ValueError("Invalid upper_anchor_quantile, cal_fraction, or learning_rate")
        for attr in ("num_boost_round", "num_leaves", "min_data_in_leaf", "num_threads", "min_train_rows"):
            require_pos_int(getattr(self, attr), attr)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")
        object.__setattr__(self, "upper_anchor_quantile", uaq)
        object.__setattr__(self, "cal_fraction", cf)
        object.__setattr__(self, "learning_rate", lr)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CqrGbdtBridgeConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid CqrGbdtBridgeConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


def _train_quantile_booster(
    x: NDArray[np.float64], y: NDArray[np.float64], alpha: float, config: CqrGbdtBridgeConfig
) -> Any:
    params: dict[str, object] = {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": min(config.min_data_in_leaf, max(2, x.shape[0] // 4)),
        "num_threads": config.num_threads,
        "deterministic": True,
        "seed": 42,
        "verbosity": -1,
        "force_col_wise": True,
    }
    return lgb.train(params, lgb.Dataset(x, label=y, free_raw_data=False), num_boost_round=config.num_boost_round)


def _split_train_cal(
    ts: NDArray[np.int64], cal_fraction: float, embargo_seconds: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    uniq = np.unique(ts)
    if uniq.size < 4:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    split_pos = max(1, int(round(uniq.size * (1.0 - cal_fraction))))
    cal_start = int(uniq[min(split_pos, uniq.size - 1)])
    return np.flatnonzero(ts <= cal_start - embargo_seconds), np.flatnonzero(ts >= cal_start)


class CqrGbdtBridgeForecaster(Forecaster):

    def __init__(
        self,
        config: CqrGbdtBridgeConfig,
        *,
        q50_model_str: str | None,
        qhi_model_str: str | None,
        spread_floor: float,
        tail: EvtConformalTail,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
    ) -> None:
        self._config = config
        self._q50_model_str = q50_model_str
        self._qhi_model_str = qhi_model_str
        self._q50_booster: Any = lgb.Booster(model_str=q50_model_str) if q50_model_str else None
        self._qhi_booster: Any = lgb.Booster(model_str=qhi_model_str) if qhi_model_str else None
        self._spread_floor = max(require_finite_float(spread_floor, "spread_floor"), 1e-4)
        self._tail = tail
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._spec = ForecasterSpec(
            name=CQR_GBDT_MODEL_NAME,
            version=CQR_GBDT_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Conformalized Quantile Regression LightGBM with per-series GPD bridge.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "q50_model_str": self._q50_model_str,
            "qhi_model_str": self._qhi_model_str,
            "spread_floor": self._spread_floor,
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
        x_row = row.reshape(1, -1)
        q50 = 0.0 if self._q50_booster is None else float(self._q50_booster.predict(x_row)[0])
        qhi = 1.0 if self._qhi_booster is None else float(self._qhi_booster.predict(x_row)[0])
        spread = max(qhi - q50, self._spread_floor)
        tail = select_series_tail(context.series.canonical_id, self._series_tails, self._tail)
        delta_norm = q50 if request.target_quantile <= 0.50 else qhi + predict_tail_quantile(tail, request.target_quantile) * spread
        meta = (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            (baseline + delta_norm * r_scale) * grid.scale, self._spec.name, self._spec.version, meta,
        )


class CqrGbdtBridgeTrainable(TrainableForecaster):

    def __init__(self, config: CqrGbdtBridgeConfig | None = None, **overrides: object) -> None:
        base = CqrGbdtBridgeConfig() if config is None else config
        self._config = CqrGbdtBridgeConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=CQR_GBDT_MODEL_NAME,
            version=CQR_GBDT_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Conformalized Quantile Regression LightGBM with per-series GPD bridge.",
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
        tr_idx, cal_idx = _split_train_cal(ds.timestamps_utc, self._config.cal_fraction, horizon_seconds)
        if ds.targets.size < self._config.min_train_rows or tr_idx.size < 16 or cal_idx.size < 8:
            return CqrGbdtBridgeForecaster(
                self._config, q50_model_str=None, qhi_model_str=None,
                spread_floor=0.05, tail=cold_start_tail(1.0), is_cold_start=True,
            )
        b50 = _train_quantile_booster(ds.features[tr_idx], ds.targets[tr_idx], 0.50, self._config)
        bhi = _train_quantile_booster(ds.features[tr_idx], ds.targets[tr_idx], self._config.upper_anchor_quantile, self._config)
        p50 = np.asarray(b50.predict(ds.features[cal_idx]), dtype=np.float64)
        phi = np.asarray(bhi.predict(ds.features[cal_idx]), dtype=np.float64)
        spread_floor = max(0.05 * float(np.std(ds.targets[tr_idx])), 1e-4)
        scores = (ds.targets[cal_idx] - phi) / np.maximum(phi - p50, spread_floor)
        sids = [contexts[int(i)].series.canonical_id for i in ds.series_indices[cal_idx]]
        global_tail, series_tails = fit_per_series_tails(scores, ds.timestamps_utc[cal_idx], sids, cluster_gap_seconds=horizon_seconds)
        return CqrGbdtBridgeForecaster(
            self._config, q50_model_str=b50.model_to_string(), qhi_model_str=bhi.model_to_string(),
            spread_floor=spread_floor, tail=global_tail, series_tails=series_tails, is_cold_start=False,
        )


class CqrGbdtBridgeCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CQR_GBDT_MODEL_NAME

    @property
    def model_version(self) -> str:
        return CQR_GBDT_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return CQR_GBDT_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, CqrGbdtBridgeForecaster):
            raise TypeError(f"Expected CqrGbdtBridgeForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> CqrGbdtBridgeForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid CqrGbdtBridgeForecaster payload")
        q50_str, qhi_str = data.get("q50_model_str"), data.get("qhi_model_str")
        return CqrGbdtBridgeForecaster(
            config=CqrGbdtBridgeConfig.from_dict(data["config"]),
            q50_model_str=str(q50_str) if q50_str is not None else None,
            qhi_model_str=str(qhi_str) if qhi_str is not None else None,
            spread_floor=require_finite_float(data["spread_floor"], "spread_floor"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            series_tails=deserialize_series_tails(data.get("series_tails")),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_cqr_gbdt(params: Mapping[str, object]) -> TrainableForecaster:
    return CqrGbdtBridgeTrainable(None, **params) if params else CqrGbdtBridgeTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=CqrGbdtBridgeTrainable().spec,
    factory=_build_cqr_gbdt,
    codecs=(CqrGbdtBridgeCodec(),),
)
