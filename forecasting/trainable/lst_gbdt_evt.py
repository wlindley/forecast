from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math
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

LST_GBDT_MODEL_NAME = "lst_gbdt_evt"
LST_GBDT_MODEL_VERSION = "1"
LST_GBDT_FORMAT_VERSION = "1"
_SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class LstGbdtEvtConfig:

    train_lookback_seconds: int = 60 * _SECONDS_PER_DAY
    predict_lookback_seconds: int = 35 * _SECONDS_PER_DAY
    max_staleness_seconds: int = 3_600
    num_boost_round: int = 80
    scale_boost_round: int = 40
    num_leaves: int = 15
    min_data_in_leaf: int = 20
    learning_rate: float = 0.08
    num_threads: int = 2
    oof_folds: int = 3
    min_train_rows: int = 48
    normalize_by_active_entities: bool = True

    def __post_init__(self) -> None:
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        for attr in ("num_boost_round", "scale_boost_round", "num_leaves", "min_data_in_leaf", "num_threads", "oof_folds", "min_train_rows"):
            require_pos_int(getattr(self, attr), attr)
        lr = require_finite_float(self.learning_rate, "learning_rate")
        if not (0.0 < lr <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {lr!r}")
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError("normalize_by_active_entities must be bool")
        object.__setattr__(self, "learning_rate", lr)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LstGbdtEvtConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid LstGbdtEvtConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


def _train_lgb_booster(
    x: NDArray[np.float64], y: NDArray[np.float64], objective: str, num_rounds: int, config: LstGbdtEvtConfig
) -> Any:
    params: dict[str, object] = {
        "objective": objective,
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "min_data_in_leaf": min(config.min_data_in_leaf, max(2, x.shape[0] // 4)),
        "num_threads": config.num_threads,
        "deterministic": True,
        "seed": 42,
        "verbosity": -1,
        "force_col_wise": True,
    }
    return lgb.train(params, lgb.Dataset(x, label=y, free_raw_data=False), num_boost_round=num_rounds)


def _oof_gbdt_residuals(
    x: NDArray[np.float64], y: NDArray[np.float64], ts: NDArray[np.int64],
    horizon_seconds: int, config: LstGbdtEvtConfig,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    folds = make_time_blocked_folds(ts, config.oof_folds, horizon_seconds)
    oof_e: list[NDArray[np.float64]] = []
    oof_idx: list[NDArray[np.intp]] = []
    for fold in folds:
        if fold.train_idx.size < 16:
            continue
        booster = _train_lgb_booster(x[fold.train_idx], y[fold.train_idx], "huber", config.num_boost_round, config)
        oof_e.append(y[fold.val_idx] - np.asarray(booster.predict(x[fold.val_idx]), dtype=np.float64))
        oof_idx.append(fold.val_idx)
    if not oof_e:
        booster = _train_lgb_booster(x, y, "huber", config.num_boost_round, config)
        return y - np.asarray(booster.predict(x), dtype=np.float64), np.arange(y.size, dtype=np.intp)
    return np.concatenate(oof_e), np.concatenate(oof_idx)


class LstGbdtEvtForecaster(Forecaster):

    def __init__(
        self,
        config: LstGbdtEvtConfig,
        *,
        loc_model_str: str | None,
        scale_model_str: str | None,
        scale_floor: float,
        tail: EvtConformalTail,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
    ) -> None:
        self._config = config
        self._loc_model_str = loc_model_str
        self._scale_model_str = scale_model_str
        self._loc_booster: Any = lgb.Booster(model_str=loc_model_str) if loc_model_str else None
        self._scale_booster: Any = lgb.Booster(model_str=scale_model_str) if scale_model_str else None
        self._scale_floor = max(require_finite_float(scale_floor, "scale_floor"), 1e-4)
        self._tail = tail
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._spec = ForecasterSpec(
            name=LST_GBDT_MODEL_NAME,
            version=LST_GBDT_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Location-Scale-Tail LightGBM forecaster with per-series EVT-conformal upper tail.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "loc_model_str": self._loc_model_str,
            "scale_model_str": self._scale_model_str,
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
        x_row = row.reshape(1, -1)
        mu_norm = 0.0 if self._loc_booster is None else float(self._loc_booster.predict(x_row)[0])
        sig_norm = max(1.0 if self._scale_booster is None else float(self._scale_booster.predict(x_row)[0]), self._scale_floor)
        tail = select_series_tail(context.series.canonical_id, self._series_tails, self._tail)
        pred_kw = (baseline + (mu_norm + sig_norm * predict_tail_quantile(tail, request.target_quantile)) * r_scale) * grid.scale
        meta = (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version, meta,
        )


class LstGbdtEvtTrainable(TrainableForecaster):

    def __init__(self, config: LstGbdtEvtConfig | None = None, **overrides: object) -> None:
        base = LstGbdtEvtConfig() if config is None else config
        self._config = LstGbdtEvtConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=LST_GBDT_MODEL_NAME,
            version=LST_GBDT_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Location-Scale-Tail LightGBM forecaster with per-series EVT-conformal upper tail.",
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
            return LstGbdtEvtForecaster(
                self._config, loc_model_str=None, scale_model_str=None,
                scale_floor=0.05, tail=cold_start_tail(1.0), is_cold_start=True,
            )
        loc_booster = _train_lgb_booster(ds.features, ds.targets, "huber", self._config.num_boost_round, self._config)
        oof_e, oof_idx = _oof_gbdt_residuals(ds.features, ds.targets, ds.timestamps_utc, horizon_seconds, self._config)
        pos_e = np.maximum(oof_e, 0.0) * math.sqrt(2.0 * math.pi)
        scale_floor = max(0.05 * max(float(np.mean(pos_e)), float(np.std(oof_e)), 1e-4), 1e-4)
        sc_booster = _train_lgb_booster(ds.features[oof_idx], pos_e, "regression", self._config.scale_boost_round, self._config)
        pred_sc = np.maximum(np.asarray(sc_booster.predict(ds.features[oof_idx]), dtype=np.float64), scale_floor)
        sids = [contexts[int(i)].series.canonical_id for i in ds.series_indices[oof_idx]]
        global_tail, series_tails = fit_per_series_tails(
            oof_e / pred_sc, ds.timestamps_utc[oof_idx], sids, cluster_gap_seconds=horizon_seconds
        )
        return LstGbdtEvtForecaster(
            self._config, loc_model_str=loc_booster.model_to_string(),
            scale_model_str=sc_booster.model_to_string(), scale_floor=scale_floor,
            tail=global_tail, series_tails=series_tails, is_cold_start=False,
        )


class LstGbdtEvtCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return LST_GBDT_MODEL_NAME

    @property
    def model_version(self) -> str:
        return LST_GBDT_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return LST_GBDT_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, LstGbdtEvtForecaster):
            raise TypeError(f"Expected LstGbdtEvtForecaster, got {type(forecaster).__name__}")
        return json.dumps(forecaster.to_payload(), sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> LstGbdtEvtForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid LstGbdtEvtForecaster payload")
        loc_str, sc_str = data.get("loc_model_str"), data.get("scale_model_str")
        return LstGbdtEvtForecaster(
            config=LstGbdtEvtConfig.from_dict(data["config"]),
            loc_model_str=str(loc_str) if loc_str is not None else None,
            scale_model_str=str(sc_str) if sc_str is not None else None,
            scale_floor=require_finite_float(data["scale_floor"], "scale_floor"),
            tail=EvtConformalTail.from_dict(data["tail"]),
            series_tails=deserialize_series_tails(data.get("series_tails")),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_lst_gbdt(params: Mapping[str, object]) -> TrainableForecaster:
    return LstGbdtEvtTrainable(None, **params) if params else LstGbdtEvtTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=LstGbdtEvtTrainable().spec,
    factory=_build_lst_gbdt,
    codecs=(LstGbdtEvtCodec(),),
)
