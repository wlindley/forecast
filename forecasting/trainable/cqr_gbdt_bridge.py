from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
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
from forecasting.trainable._features import DirectHorizonDataset, build_direct_dataset, build_feature_vector
from forecasting.trainable._oof_tail import (
    EvtConformalTail,
    cold_start_tail,
    decode_versioned_json,
    deserialize_series_tails,
    encode_versioned_json,
    fit_family_conformal_tails,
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
CQR_GBDT_MODEL_VERSION = "2"
CQR_GBDT_FORMAT_VERSION = "3"
_CQR_GBDT_V1_VERSION = "1"
_CQR_GBDT_V1_FORMAT_VERSION = "2"
_SECONDS_PER_DAY = 86_400
_MAX_LOSO_FOLDS = 5


@dataclass(frozen=True)
class CqrGbdtBridgeConfig:

    train_lookback_seconds: int = 120 * _SECONDS_PER_DAY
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
        family_tails: Mapping[str, EvtConformalTail] | None = None,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
        model_version: str = CQR_GBDT_MODEL_VERSION,
    ) -> None:
        self._config = config
        self._q50_model_str = q50_model_str
        self._qhi_model_str = qhi_model_str
        self._q50_booster: Any = lgb.Booster(model_str=q50_model_str) if q50_model_str else None
        self._qhi_booster: Any = lgb.Booster(model_str=qhi_model_str) if qhi_model_str else None
        self._spread_floor = max(require_finite_float(spread_floor, "spread_floor"), 1e-4)
        self._tail = tail
        self._family_tails = dict(family_tails or {})
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._spec = ForecasterSpec(
            name=CQR_GBDT_MODEL_NAME,
            version=model_version,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description="Conformalized Quantile Regression LightGBM with family-scoped ExtremeConformal bridge.",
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
            "q50_model_str": self._q50_model_str,
            "qhi_model_str": self._qhi_model_str,
            "spread_floor": self._spread_floor,
            "tail": self._tail.to_dict(),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def to_payload(self) -> dict[str, object]:
        return {
            **self.to_v1_payload(),
            "family_tails": serialize_series_tails(self._family_tails),
        }

    def _calibrated_delta(
        self, series_id: str, x_row: NDArray[np.float64], target_q: float, target_hour: int
    ) -> float:
        q50 = 0.0 if self._q50_booster is None else float(self._q50_booster.predict(x_row)[0])
        if target_q <= 0.50:
            return q50
        qhi = 1.0 if self._qhi_booster is None else float(self._qhi_booster.predict(x_row)[0])
        spread = max(qhi - q50, self._spread_floor)
        tail = select_series_tail(series_id, self._series_tails, self._tail, family_tails=self._family_tails)
        return qhi + predict_tail_quantile(tail, target_q, local_hour=target_hour) * spread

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
        target_hour = datetime.fromtimestamp(request.target_utc, tz).hour
        delta_norm = self._calibrated_delta(context.series.canonical_id, row.reshape(1, -1), request.target_quantile, target_hour)
        meta = (("cold_start", str(self._is_cold_start).lower()), ("staleness_seconds", str(staleness)))
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            (baseline + delta_norm * r_scale) * grid.scale, self._spec.name, self._spec.version, meta,
        )


def _cold_start_forecaster(config: CqrGbdtBridgeConfig) -> CqrGbdtBridgeForecaster:
    return CqrGbdtBridgeForecaster(
        config, q50_model_str=None, qhi_model_str=None,
        spread_floor=0.05, tail=cold_start_tail(1.0, n_eff=1.0), is_cold_start=True,
    )


def _fit_boosters_and_scores(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    tr_idx: NDArray[np.intp],
    cal_idx: NDArray[np.intp],
    config: CqrGbdtBridgeConfig,
) -> tuple[str, str, float, NDArray[np.float64]]:
    b50 = _train_quantile_booster(features[tr_idx], targets[tr_idx], 0.50, config)
    bhi = _train_quantile_booster(features[tr_idx], targets[tr_idx], config.upper_anchor_quantile, config)
    p50 = np.asarray(b50.predict(features[cal_idx]), dtype=np.float64)
    phi = np.asarray(bhi.predict(features[cal_idx]), dtype=np.float64)
    spread_floor = max(0.05 * float(np.std(targets[tr_idx])), 1e-4)
    scores = (targets[cal_idx] - phi) / np.maximum(phi - p50, spread_floor)
    return str(b50.model_to_string()), str(bhi.model_to_string()), spread_floor, scores


def _calibrate_forecaster(
    config: CqrGbdtBridgeConfig,
    contexts: Sequence[ForecastContext],
    q50_str: str,
    qhi_str: str,
    spread_floor: float,
    scores: NDArray[np.float64],
    target_ts: NDArray[np.int64],
    series_indices: NDArray[np.int64],
    horizon_seconds: int,
) -> CqrGbdtBridgeForecaster:
    sids = [contexts[int(i)].series.canonical_id for i in series_indices]
    tz_map = {ctx.series.canonical_id: ctx.timezone for ctx in contexts}
    cal = fit_family_conformal_tails(
        scores, target_ts, sids,
        horizon_seconds=horizon_seconds, timezones=tz_map, use_tod_scaling=True,
    )
    return CqrGbdtBridgeForecaster(
        config, q50_model_str=q50_str, qhi_model_str=qhi_str,
        spread_floor=spread_floor, tail=cal.prior_tail, family_tails=cal.family_tails,
        series_tails=cal.series_tails, is_cold_start=False,
    )


def _fit_split_calibration(
    ds: DirectHorizonDataset, contexts: Sequence[ForecastContext],
    tr_idx: NDArray[np.intp], cal_idx: NDArray[np.intp],
    horizon_seconds: int, config: CqrGbdtBridgeConfig,
) -> CqrGbdtBridgeForecaster:
    q50_str, qhi_str, spread_floor, scores = _fit_boosters_and_scores(
        ds.features, ds.targets, tr_idx, cal_idx, config
    )
    return _calibrate_forecaster(
        config, contexts, q50_str, qhi_str, spread_floor, scores,
        ds.timestamps_utc[cal_idx] + horizon_seconds, ds.series_indices[cal_idx], horizon_seconds,
    )


def _collect_loso_predictions(
    ds: DirectHorizonDataset, unique_series: NDArray[np.int64], config: CqrGbdtBridgeConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_groups = min(int(unique_series.size), _MAX_LOSO_FOLDS)
    oof_p50 = np.full(ds.targets.size, np.nan, dtype=np.float64)
    oof_phi = np.full(ds.targets.size, np.nan, dtype=np.float64)
    for g in range(n_groups):
        grp = unique_series[g::n_groups]
        val_mask = np.isin(ds.series_indices, grp)
        tr_mask = ~val_mask
        if int(np.sum(tr_mask)) < 16 or int(np.sum(val_mask)) < 1:
            continue
        f50 = _train_quantile_booster(ds.features[tr_mask], ds.targets[tr_mask], 0.50, config)
        fhi = _train_quantile_booster(ds.features[tr_mask], ds.targets[tr_mask], config.upper_anchor_quantile, config)
        oof_p50[val_mask] = np.asarray(f50.predict(ds.features[val_mask]), dtype=np.float64)
        oof_phi[val_mask] = np.asarray(fhi.predict(ds.features[val_mask]), dtype=np.float64)
    return oof_p50, oof_phi


def _fit_loso_oof(
    ds: DirectHorizonDataset, contexts: Sequence[ForecastContext],
    horizon_seconds: int, config: CqrGbdtBridgeConfig,
) -> CqrGbdtBridgeForecaster | None:
    unique_series = np.unique(ds.series_indices)
    if unique_series.size < 2:
        return None
    oof_p50, oof_phi = _collect_loso_predictions(ds, unique_series, config)
    ok = np.isfinite(oof_p50) & np.isfinite(oof_phi)
    if int(np.sum(ok)) < 8:
        return None
    spread_floor = max(0.05 * float(np.std(ds.targets)), 1e-4)
    scores = (ds.targets[ok] - oof_phi[ok]) / np.maximum(oof_phi[ok] - oof_p50[ok], spread_floor)
    b50 = _train_quantile_booster(ds.features, ds.targets, 0.50, config)
    bhi = _train_quantile_booster(ds.features, ds.targets, config.upper_anchor_quantile, config)
    return _calibrate_forecaster(
        config, contexts, str(b50.model_to_string()), str(bhi.model_to_string()), spread_floor, scores,
        ds.timestamps_utc[ok] + horizon_seconds, ds.series_indices[ok], horizon_seconds,
    )
class CqrGbdtBridgeTrainable(TrainableForecaster):

    def __init__(self, config: CqrGbdtBridgeConfig | None = None, **overrides: object) -> None:
        base = CqrGbdtBridgeConfig() if config is None else config
        self._config = CqrGbdtBridgeConfig(**{**base.to_dict(), **overrides}) if overrides else base  # type: ignore[arg-type]
        self._spec = ForecasterSpec(
            name=CQR_GBDT_MODEL_NAME,
            version=CQR_GBDT_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description="Conformalized Quantile Regression LightGBM with family-scoped ExtremeConformal bridge.",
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
            return _cold_start_forecaster(self._config)
        tr_idx, cal_idx = _split_train_cal(ds.timestamps_utc, self._config.cal_fraction, horizon_seconds)
        if tr_idx.size >= 16 and cal_idx.size >= 8:
            return _fit_split_calibration(ds, contexts, tr_idx, cal_idx, horizon_seconds, self._config)
        loso = _fit_loso_oof(ds, contexts, horizon_seconds, self._config)
        if loso is not None:
            return loso
        span = int(ds.timestamps_utc.max() - ds.timestamps_utc.min())
        gap = min(horizon_seconds, max(0, span // 4))
        tr_idx, cal_idx = _split_train_cal(ds.timestamps_utc, self._config.cal_fraction, gap)
        if tr_idx.size >= 16 and cal_idx.size >= 8:
            return _fit_split_calibration(ds, contexts, tr_idx, cal_idx, horizon_seconds, self._config)
        return _cold_start_forecaster(self._config)


def _deserialize_cqr_gbdt(data: Mapping[str, object], model_version: str) -> CqrGbdtBridgeForecaster:
    raw_cfg = data["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("Invalid CqrGbdtBridgeConfig payload")
    q50_str, qhi_str = data.get("q50_model_str"), data.get("qhi_model_str")
    return CqrGbdtBridgeForecaster(
        config=CqrGbdtBridgeConfig.from_dict(raw_cfg),
        q50_model_str=str(q50_str) if q50_str is not None else None,
        qhi_model_str=str(qhi_str) if qhi_str is not None else None,
        spread_floor=require_finite_float(data["spread_floor"], "spread_floor"),
        tail=EvtConformalTail.from_dict(data["tail"]),  # type: ignore[arg-type]
        family_tails=deserialize_series_tails(data.get("family_tails")) if model_version == CQR_GBDT_MODEL_VERSION else {},
        series_tails=deserialize_series_tails(data.get("series_tails")),
        is_cold_start=bool(data.get("is_cold_start", False)),
        model_version=model_version,
    )


class CqrGbdtBridgeV1Codec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return CQR_GBDT_MODEL_NAME

    @property
    def model_version(self) -> str:
        return _CQR_GBDT_V1_VERSION

    @property
    def format_version(self) -> str:
        return _CQR_GBDT_V1_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, CqrGbdtBridgeForecaster):
            raise TypeError(f"Expected CqrGbdtBridgeForecaster, got {type(forecaster).__name__}")
        if forecaster.spec.version != _CQR_GBDT_V1_VERSION:
            raise ValueError(f"CqrGbdtBridgeV1Codec cannot serialize version {forecaster.spec.version!r}")
        return encode_versioned_json(forecaster.to_v1_payload(), _CQR_GBDT_V1_FORMAT_VERSION)

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> CqrGbdtBridgeForecaster:
        data = decode_versioned_json(
            payload, manifest.format_version, _CQR_GBDT_V1_FORMAT_VERSION, "CqrGbdtBridgeForecaster"
        )
        return _deserialize_cqr_gbdt(data, _CQR_GBDT_V1_VERSION)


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
        if forecaster.spec.version != CQR_GBDT_MODEL_VERSION:
            raise ValueError(f"CqrGbdtBridgeCodec cannot serialize version {forecaster.spec.version!r}")
        return encode_versioned_json(forecaster.to_payload(), CQR_GBDT_FORMAT_VERSION)

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> CqrGbdtBridgeForecaster:
        data = decode_versioned_json(
            payload, manifest.format_version, CQR_GBDT_FORMAT_VERSION, "CqrGbdtBridgeForecaster"
        )
        return _deserialize_cqr_gbdt(data, CQR_GBDT_MODEL_VERSION)


def _build_cqr_gbdt(params: Mapping[str, object]) -> TrainableForecaster:
    return CqrGbdtBridgeTrainable(None, **params) if params else CqrGbdtBridgeTrainable()


REGISTRATION = TrainableForecasterRegistration(
    spec=CqrGbdtBridgeTrainable().spec,
    factory=_build_cqr_gbdt,
    codecs=(CqrGbdtBridgeV1Codec(), CqrGbdtBridgeCodec()),
)
