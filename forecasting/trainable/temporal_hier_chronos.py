from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    Forecaster,
    ForecasterCodec,
    TrainableForecaster,
    TrainableForecasterRegistration,
    validate_can_predict_args,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines._chronos3_runtime import (
    DEFAULT_CHRONOS3_MODEL_ID,
    IDX_Q50 as C3_IDX_Q50,
    IDX_Q99 as C3_IDX_Q99,
    MAX_CONTEXT_STEPS as C3_MAX_CONTEXT_STEPS,
    MAX_NATIVE_PREDICTION_STEPS as C3_MAX_PRED_STEPS,
    NATIVE_QUANTILES as C3_NATIVE_QUANTILES,
    TorchChronos3Backend,
)
from forecasting.baselines._chronos_shared import (
    ChronosBackend,
    ChronosInferenceRequest,
    build_calendar_covariates,
)
from forecasting.models import (
    ArtifactManifest,
    ComputeTier,
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
    require_aligned_span,
)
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
from forecasting.trainable._series import SECONDS_PER_DAY, DenseSeriesGrid, extract_series_grid
from forecasting.trainable._temporal_hier_chronos_crest import (
    CompleteBlockSeries,
    DiurnalCrestModel,
    block_seconds_for_horizon,
    build_complete_blocks,
    evaluate_slot_anchor,
    fit_diurnal_crest_model,
    project_block_crest,
    target_block_start,
)

TEMPORAL_HIER_CHRONOS_MODEL_NAME = "temporal_hier_chronos"
TEMPORAL_HIER_CHRONOS_MODEL_VERSION = "1"
TEMPORAL_HIER_CHRONOS_FORMAT_VERSION = "1"
_DESCRIPTION = (
    "Multi-resolution Chronos-3 coarse block forecaster with causal zero-sum diurnal crest "
    "disaggregation and family-scoped ExtremeConformal calibration."
)
_MAX_CACHE_ENTRIES = 64
_BlockCache = dict[tuple[str, int, int, int], NDArray[np.float64]]
_CrestCache = dict[tuple[str, int, int], DiurnalCrestModel]


@dataclass(frozen=True)
class TemporalHierChronosConfig:

    model_id: str = DEFAULT_CHRONOS3_MODEL_ID
    device: str = "cpu"
    train_lookback_seconds: int = 90 * SECONDS_PER_DAY
    predict_lookback_seconds: int = 30 * SECONDS_PER_DAY
    max_staleness_seconds: int = 3600
    context_steps: int = 512
    origins_per_series: int = 16
    min_valid_blocks: int = 12
    normalize_by_active_entities: bool = True
    use_calendar_covariates: bool = True
    symmetric_averaging: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        require_aligned_span(self.train_lookback_seconds, "train_lookback_seconds", allow_zero=False)
        plb = require_aligned_span(self.predict_lookback_seconds, "predict_lookback_seconds", allow_zero=False)
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > plb:
            raise ValueError("max_staleness_seconds must be <= predict_lookback_seconds")
        ctx = require_pos_int(self.context_steps, "context_steps")
        if ctx > C3_MAX_CONTEXT_STEPS:
            raise ValueError(f"context_steps ({ctx}) exceeds Chronos-3 limit ({C3_MAX_CONTEXT_STEPS})")
        require_pos_int(self.origins_per_series, "origins_per_series")
        require_pos_int(self.min_valid_blocks, "min_valid_blocks")
        for flag in ("normalize_by_active_entities", "use_calendar_covariates", "symmetric_averaging"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be bool")

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TemporalHierChronosConfig:
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Invalid TemporalHierChronosConfig keys: {sorted(data)}")
        return cls(**data)  # type: ignore[arg-type]


def _resolve_config(
    base: TemporalHierChronosConfig, overrides: Mapping[str, object]
) -> TemporalHierChronosConfig:
    if not overrides:
        return base
    valid = {f.name for f in fields(TemporalHierChronosConfig)}
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"Unknown TemporalHierChronosConfig parameters: {sorted(unknown)!r}")
    merged: dict[str, object] = {f.name: getattr(base, f.name) for f in fields(TemporalHierChronosConfig)}
    merged.update(overrides)
    return TemporalHierChronosConfig(**merged)  # type: ignore[arg-type]


def _build_backend(config: TemporalHierChronosConfig, backend: ChronosBackend | None) -> ChronosBackend:
    if backend is not None:
        if not isinstance(backend, ChronosBackend):
            raise TypeError(f"backend must be ChronosBackend or None, got {type(backend).__name__}")
        return backend
    return TorchChronos3Backend(config.model_id, config.device, symmetric_averaging=config.symmetric_averaging)


def _check_can_predict(
    config: TemporalHierChronosConfig, horizon_seconds: int, *, available_history_seconds: int | None = None
) -> tuple[bool, str | None]:
    horizon, available = validate_can_predict_args(
        horizon_seconds, available_history_seconds=available_history_seconds
    )
    if horizon <= SECONDS_PER_DAY:
        return (False, "temporal_hier_chronos targets multi-day horizons (> 24h)")
    block_sec = block_seconds_for_horizon(horizon)
    req_len = math.ceil(horizon / block_sec) + 1
    if req_len > C3_MAX_PRED_STEPS:
        return (False, f"horizon requires {req_len} blocks (> {C3_MAX_PRED_STEPS})")
    min_hist = config.min_valid_blocks * block_sec
    if available is not None and available < min_hist:
        return (False, f"available_history_seconds ({available}) < min required ({min_hist})")
    return (True, None)


def _build_block_request(
    blocks: CompleteBlockSeries, req_len: int, tz: ZoneInfo, config: TemporalHierChronosConfig
) -> ChronosInferenceRequest | None:
    if blocks.valid_count < config.min_valid_blocks or blocks.block_starts.size == 0:
        return None
    past_end_ts = blocks.block_starts + (blocks.block_seconds - INTERVAL_SECONDS)
    future_end_ts = int(past_end_ts[-1]) + np.arange(1, req_len + 1, dtype=np.int64) * blocks.block_seconds
    past_cov = build_calendar_covariates(past_end_ts, tz) if config.use_calendar_covariates else {}
    fut_cov = build_calendar_covariates(future_end_ts, tz) if config.use_calendar_covariates else {}
    return ChronosInferenceRequest(
        blocks.block_means.astype(np.float32), past_cov, fut_cov, req_len, C3_NATIVE_QUANTILES
    )


def _cache_put(cache: dict[object, object], key: object, value: object) -> None:
    if len(cache) >= _MAX_CACHE_ENTRIES:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _interpolate_quantile(q50: float, q99: float, sigma_tot: float, tail: EvtConformalTail, target_q: float) -> float:
    if target_q <= 0.50:
        return q50
    if target_q <= 0.99:
        return q50 + ((target_q - 0.50) / 0.49) * (q99 - q50)
    raw_z = predict_tail_quantile(tail, target_q, local_hour=None)
    return q99 + max(raw_z, 0.0) * sigma_tot


class TemporalHierChronosForecaster(Forecaster):

    def __init__(
        self,
        config: TemporalHierChronosConfig,
        *,
        tail: EvtConformalTail,
        family_tails: Mapping[str, EvtConformalTail] | None = None,
        series_tails: Mapping[str, EvtConformalTail] | None = None,
        is_cold_start: bool = False,
        backend: ChronosBackend | None = None,
    ) -> None:
        self._config = config
        self._tail = tail
        self._family_tails = dict(family_tails or {})
        self._series_tails = dict(series_tails or {})
        self._is_cold_start = is_cold_start
        self._backend = _build_backend(config, backend)
        self._block_cache: _BlockCache = {}
        self._crest_cache: _CrestCache = {}
        self._spec = ForecasterSpec(
            name=TEMPORAL_HIER_CHRONOS_MODEL_NAME,
            version=TEMPORAL_HIER_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.predict_lookback_seconds),
            description=_DESCRIPTION,
            compute_tier=ComputeTier.HEAVY,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> TemporalHierChronosConfig:
        return self._config

    @property
    def tail(self) -> EvtConformalTail:
        return self._tail

    @property
    def family_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._family_tails

    @property
    def series_tails(self) -> Mapping[str, EvtConformalTail]:
        return self._series_tails

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        return _check_can_predict(
            self._config, horizon_seconds, available_history_seconds=available_history_seconds
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "config": self._config.to_dict(),
            "tail": self._tail.to_dict(),
            "family_tails": serialize_series_tails(self._family_tails),
            "series_tails": serialize_series_tails(self._series_tails),
            "is_cold_start": self._is_cold_start,
        }

    def _get_block_quantiles(
        self, sid: str, blocks: CompleteBlockSeries, req_len: int, tz: ZoneInfo
    ) -> NDArray[np.float64] | None:
        last_b = int(blocks.block_starts[-1])
        key = (sid, last_b, blocks.block_seconds, req_len)
        cached = self._block_cache.get(key)
        if cached is not None:
            return cached
        req = _build_block_request(blocks, req_len, tz, self._config)
        if req is None:
            return None
        q_mat = self._backend.predict_quantiles(req)
        _cache_put(self._block_cache, key, q_mat)  # type: ignore[arg-type]
        return q_mat

    def _get_crest_model(
        self, sid: str, grid: DenseSeriesGrid, last_b: int, block_sec: int, tz: ZoneInfo
    ) -> DiurnalCrestModel:
        key = (sid, last_b, block_sec)
        cached = self._crest_cache.get(key)
        if cached is not None:
            return cached
        cutoff_utc = last_b + block_sec - INTERVAL_SECONDS
        cut = int(np.searchsorted(grid.timestamps_utc, cutoff_utc, side="right"))
        model = fit_diurnal_crest_model(
            grid.values[:cut], grid.timestamps_utc[:cut], block_sec, self._config.context_steps, tz
        )
        _cache_put(self._crest_cache, key, model)  # type: ignore[arg-type]
        return model

    def _predict_disaggregated(
        self, sid: str, grid: DenseSeriesGrid, blocks: CompleteBlockSeries, request: ForecastRequest, tz: ZoneInfo
    ) -> float | None:
        block_sec = blocks.block_seconds
        last_b = int(blocks.block_starts[-1])
        b_tgt = target_block_start(request.target_utc, block_sec)
        step_offset = (b_tgt - last_b) // block_sec
        req_len = max(step_offset, math.ceil(request.horizon_seconds / block_sec) + 1)
        if step_offset < 1 or req_len > C3_MAX_PRED_STEPS:
            return None
        q_mat = self._get_block_quantiles(sid, blocks, req_len, tz)
        if q_mat is None:
            return None
        row = np.maximum.accumulate(np.asarray(q_mat[step_offset - 1], dtype=np.float64))
        crest_model = self._get_crest_model(sid, grid, last_b, block_sec, tz)
        mu_crest, tod_slots = project_block_crest(
            b_tgt, block_sec, tz, crest_model.weekday_curve, crest_model.weekend_curve
        )
        slot_idx = (request.target_utc - b_tgt) // INTERVAL_SECONDS
        q50_5m, q99_5m, sigma_tot = evaluate_slot_anchor(
            float(row[C3_IDX_Q50]),
            float(row[C3_IDX_Q99]),
            float(mu_crest[slot_idx]),
            float(crest_model.sigma_eps_hi[tod_slots[slot_idx]]),
            crest_model,
        )
        tail = select_series_tail(sid, self._series_tails, self._tail, family_tails=self._family_tails)
        return _interpolate_quantile(q50_5m, q99_5m, sigma_tot, tail, request.target_quantile)

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        if not self.can_predict(request.horizon_seconds)[0]:
            return None
        grid = extract_series_grid(
            context, self._config.predict_lookback_seconds, self._config.normalize_by_active_entities
        )
        if grid.latest_ts is None or grid.latest_val is None:
            return None
        staleness = request.origin_utc - grid.latest_ts
        if staleness > self._config.max_staleness_seconds:
            return None
        block_sec = block_seconds_for_horizon(request.horizon_seconds)
        blocks = build_complete_blocks(grid.values, grid.timestamps_utc, block_sec, self._config.context_steps)
        if blocks.valid_count < self._config.min_valid_blocks or blocks.block_starts.size == 0:
            return None
        raw_pred = self._predict_disaggregated(
            context.series.canonical_id, grid, blocks, request, ZoneInfo(context.timezone)
        )
        if raw_pred is None:
            return None
        meta = (
            ("block_seconds", str(block_sec)),
            ("cold_start", str(self._is_cold_start).lower()),
            ("staleness_seconds", str(staleness)),
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            raw_pred * grid.scale, self._spec.name, self._spec.version, meta,
        )


def _select_origin_block_indices(
    blocks: CompleteBlockSeries, step_h: int, config: TemporalHierChronosConfig
) -> NDArray[np.intp]:
    n_blocks = blocks.block_starts.size
    hi = n_blocks - step_h - 1
    if hi < 0:
        return np.empty(0, dtype=np.intp)
    cum_valid = np.cumsum(np.isfinite(blocks.block_means))
    eligible = np.flatnonzero(cum_valid[: hi + 1] >= config.min_valid_blocks)
    if eligible.size == 0:
        return np.empty(0, dtype=np.intp)
    pick = np.unique(np.linspace(0, eligible.size - 1, num=min(config.origins_per_series, eligible.size), dtype=np.intp))
    return eligible[pick]


def _score_origin_target_block(
    grid: DenseSeriesGrid,
    origin_block_start: int,
    target_b_start: int,
    block_sec: int,
    row: NDArray[np.float64],
    tz: ZoneInfo,
    config: TemporalHierChronosConfig,
    sid: str,
    acc: tuple[list[float], list[int], list[str]],
) -> None:
    cutoff_utc = origin_block_start + block_sec - INTERVAL_SECONDS
    cut = int(np.searchsorted(grid.timestamps_utc, cutoff_utc, side="right"))
    model = fit_diurnal_crest_model(grid.values[:cut], grid.timestamps_utc[:cut], block_sec, config.context_steps, tz)
    mu_crest, tod_slots = project_block_crest(target_b_start, block_sec, tz, model.weekday_curve, model.weekend_curve)
    bucket_steps = max(1, block_sec // INTERVAL_SECONDS)
    i0 = (target_b_start - grid.start_utc) // INTERVAL_SECONDS
    q50_b, q99_b = float(row[C3_IDX_Q50]), float(row[C3_IDX_Q99])
    scores, ts_list, sids = acc
    for j in range(bucket_steps):
        idx = i0 + j
        if 0 <= idx < grid.values.size and math.isfinite(float(grid.values[idx])):
            _, q99_5m, sigma_tot = evaluate_slot_anchor(
                q50_b, q99_b, float(mu_crest[j]), float(model.sigma_eps_hi[tod_slots[j]]), model
            )
            scores.append((float(grid.values[idx]) - q99_5m) / sigma_tot)
            ts_list.append(int(grid.timestamps_utc[idx]))
            sids.append(sid)


def _build_series_oof_requests(
    blocks: CompleteBlockSeries,
    origin_idxs: NDArray[np.intp],
    step_h: int,
    tz: ZoneInfo,
    config: TemporalHierChronosConfig,
) -> tuple[list[ChronosInferenceRequest], list[int]]:
    requests: list[ChronosInferenceRequest] = []
    valid_origins: list[int] = []
    for b_idx in origin_idxs:
        idx_i = int(b_idx)
        lo = max(0, idx_i - config.context_steps + 1)
        sub_means = blocks.block_means[lo : idx_i + 1]
        sub = CompleteBlockSeries(
            blocks.block_starts[lo : idx_i + 1], sub_means, blocks.block_seconds, int(np.sum(np.isfinite(sub_means)))
        )
        req = _build_block_request(sub, step_h, tz, config)
        if req is not None:
            requests.append(req)
            valid_origins.append(idx_i)
    return requests, valid_origins


def _sample_series_oof_scores(
    ctx: ForecastContext,
    backend: ChronosBackend,
    horizon_seconds: int,
    config: TemporalHierChronosConfig,
    acc: tuple[list[float], list[int], list[str]],
) -> None:
    grid = extract_series_grid(ctx, config.train_lookback_seconds, config.normalize_by_active_entities)
    block_sec = block_seconds_for_horizon(horizon_seconds)
    step_h = math.ceil(horizon_seconds / block_sec)
    blocks = build_complete_blocks(grid.values, grid.timestamps_utc, block_sec, max_blocks=100_000)
    origin_idxs = _select_origin_block_indices(blocks, step_h, config)
    if origin_idxs.size == 0:
        return
    tz = ZoneInfo(ctx.timezone)
    requests, valid_origins = _build_series_oof_requests(blocks, origin_idxs, step_h, tz, config)
    if not requests:
        return
    q_mats = backend.predict_quantiles_batch(requests)
    sid = ctx.series.canonical_id
    for req_i, b_idx in enumerate(valid_origins):
        row = np.maximum.accumulate(np.asarray(q_mats[req_i][step_h - 1], dtype=np.float64))
        _score_origin_target_block(
            grid, int(blocks.block_starts[b_idx]), int(blocks.block_starts[b_idx + step_h]),
            block_sec, row, tz, config, sid, acc,
        )


class TemporalHierChronosTrainable(TrainableForecaster):

    def __init__(
        self,
        config: TemporalHierChronosConfig | None = None,
        *,
        backend: ChronosBackend | None = None,
        **overrides: object,
    ) -> None:
        base = TemporalHierChronosConfig() if config is None else config
        self._config = _resolve_config(base, overrides)
        self._backend = _build_backend(self._config, backend)
        self._spec = ForecasterSpec(
            name=TEMPORAL_HIER_CHRONOS_MODEL_NAME,
            version=TEMPORAL_HIER_CHRONOS_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.predict_lookback_seconds),
            description=_DESCRIPTION,
            compute_tier=ComputeTier.HEAVY,
        )
        self._train_history = HistorySpec(lookback_seconds=self._config.train_lookback_seconds)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> TemporalHierChronosConfig:
        return self._config

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        return _check_can_predict(
            self._config, horizon_seconds, available_history_seconds=available_history_seconds
        )

    def fit(
        self, training_contexts: Sequence[ForecastContext], *, horizon_seconds: int, target_quantile: float = 0.999
    ) -> Forecaster:
        contexts = validate_fit_inputs(
            training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile
        )
        ok, reason = self.can_predict(horizon_seconds)
        if not ok:
            raise ValueError(reason or f"Unsupported horizon_seconds={horizon_seconds}")
        acc: tuple[list[float], list[int], list[str]] = ([], [], [])
        for ctx in contexts:
            _sample_series_oof_scores(ctx, self._backend, horizon_seconds, self._config, acc)
        if len(acc[0]) < 4:
            return TemporalHierChronosForecaster(
                self._config, tail=cold_start_tail(0.25, n_eff=1.0), is_cold_start=True, backend=self._backend
            )
        tz_map = {ctx.series.canonical_id: ctx.timezone for ctx in contexts}
        cal = fit_family_conformal_tails(
            np.asarray(acc[0], dtype=np.float64), np.asarray(acc[1], dtype=np.int64), acc[2],
            horizon_seconds=horizon_seconds, timezones=tz_map, use_tod_scaling=False, min_series_samples=8,
        )
        return TemporalHierChronosForecaster(
            self._config, tail=cal.prior_tail, family_tails=cal.family_tails,
            series_tails=cal.series_tails, is_cold_start=False, backend=self._backend,
        )


class TemporalHierChronosCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return TEMPORAL_HIER_CHRONOS_MODEL_NAME

    @property
    def model_version(self) -> str:
        return TEMPORAL_HIER_CHRONOS_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return TEMPORAL_HIER_CHRONOS_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, TemporalHierChronosForecaster):
            raise TypeError(f"Expected TemporalHierChronosForecaster, got {type(forecaster).__name__}")
        return encode_versioned_json(forecaster.to_payload(), TEMPORAL_HIER_CHRONOS_FORMAT_VERSION)

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> TemporalHierChronosForecaster:
        data = decode_versioned_json(
            payload, manifest.format_version, TEMPORAL_HIER_CHRONOS_FORMAT_VERSION, "TemporalHierChronosForecaster"
        )
        raw_cfg = data["config"]
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("Invalid TemporalHierChronosConfig payload")
        return TemporalHierChronosForecaster(
            config=TemporalHierChronosConfig.from_dict(raw_cfg),
            tail=EvtConformalTail.from_dict(data["tail"]),  # type: ignore[arg-type]
            family_tails=deserialize_series_tails(data.get("family_tails")),
            series_tails=deserialize_series_tails(data.get("series_tails")),
            is_cold_start=bool(data.get("is_cold_start", False)),
        )


def _build_temporal_hier_chronos(params: Mapping[str, object]) -> TrainableForecaster:
    return TemporalHierChronosTrainable(None, backend=None, **params)


REGISTRATION = TrainableForecasterRegistration(
    spec=TemporalHierChronosTrainable().spec,
    factory=_build_temporal_hier_chronos,
    codecs=(TemporalHierChronosCodec(),),
)
