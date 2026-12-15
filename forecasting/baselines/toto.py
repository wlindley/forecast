from __future__ import annotations

from collections.abc import Mapping, Sequence
import json

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.base import (
    DirectForecasterRegistration, Forecaster, ForecasterCodec, validate_predict_inputs,
)
from forecasting.baselines._toto_backend import NATIVE_QUANTILES, TorchTotoBackend, TotoBackend
from forecasting.baselines._toto_math import (
    CONFIG_KEYS, DEFAULT_CHECKPOINT_ID, DEFAULT_CONTEXT_STEPS, DEFAULT_MAX_STALENESS_SECONDS,
    DEFAULT_MIN_VALID_POINTS, DEFAULT_TAIL_DF, MAX_CONTEXT_STEPS, TotoConfig,
    extrapolate_toto_quantile, latest_valid_clamped, materialize_context_grid,
)
from forecasting.models import (
    ArtifactManifest, Forecast, ForecastContext, ForecasterSpec, ForecastRequest, HistoryPoint, HistorySpec,
)

TOTO_MODEL_NAME = "toto_2_22m"
TOTO_MODEL_VERSION = "1"
TOTO_FORMAT_VERSION = "1"
TOTO_DEFAULT_BATCH_SIZE = 8

__all__ = [
    "DEFAULT_CHECKPOINT_ID", "DEFAULT_CONTEXT_STEPS", "DEFAULT_MAX_STALENESS_SECONDS",
    "DEFAULT_MIN_VALID_POINTS", "DEFAULT_TAIL_DF", "MAX_CONTEXT_STEPS", "NATIVE_QUANTILES",
    "REGISTRATION", "TOTO_FORMAT_VERSION", "TOTO_MODEL_NAME", "TOTO_MODEL_VERSION",
    "TorchTotoBackend", "TotoBackend", "TotoCodec", "TotoConfig", "TotoForecaster",
    "extrapolate_toto_quantile",
]


def _build_toto_metadata(
    config: TotoConfig,
    latest: HistoryPoint,
    staleness: int,
    context_len: int,
    valid_count: int,
    sorted_q: NDArray[np.float64],
    scale: float,
    tail_extrap: bool,
) -> tuple[tuple[str, str], ...]:
    return (
        ("checkpoint_id", config.checkpoint_id),
        ("source_timestamp_utc", str(latest.timestamp_utc)),
        ("staleness_seconds", str(staleness)),
        ("context_steps", str(context_len)),
        ("valid_points", str(valid_count)),
        ("q50_kw", f"{float(sorted_q[4]) * scale:.6f}"),
        ("q90_kw", f"{float(sorted_q[8]) * scale:.6f}"),
        ("tail_extrapolated", "1" if tail_extrap else "0"),
        ("tail_df", f"{config.tail_df:g}"),
        ("anchor_active_entities", str(latest.active_entities)),
    )


class TotoForecaster(Forecaster):

    def __init__(self, config: TotoConfig | None = None, *, backend: TotoBackend | None = None) -> None:
        if config is None:
            config = TotoConfig()
        elif not isinstance(config, TotoConfig):
            raise TypeError(f"config must be TotoConfig, got {type(config).__name__}")
        if backend is None:
            backend = TorchTotoBackend()
        elif not isinstance(backend, TotoBackend):
            raise TypeError(f"backend must implement TotoBackend, got {type(backend).__name__}")
        self._config = config
        self._backend = backend
        self._spec = ForecasterSpec(
            name=TOTO_MODEL_NAME,
            version=TOTO_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=config.context_steps * INTERVAL_SECONDS),
            description=(
                "Zero-shot Datadog Toto 2.0 quantile forecaster with conservative Student-t "
                "heavy-tail extrapolation above q=0.90."
            ),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> TotoConfig:
        return self._config

    @property
    def preferred_batch_size(self) -> int:
        return TOTO_DEFAULT_BATCH_SIZE

    def _prepare_item(
        self, context: ForecastContext, request: ForecastRequest
    ) -> tuple[HistoryPoint, NDArray[np.float32], NDArray[np.bool_], int, int, int] | None:
        validate_predict_inputs(context, request)
        latest = latest_valid_clamped(context.target.points, context.as_of_utc)
        if latest is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        grid = materialize_context_grid(
            context.target.points,
            latest.timestamp_utc,
            self._config.context_steps,
            self._config.min_valid_points,
            self._config.normalize_by_active_entities,
        )
        if grid is None:
            return None
        values, valid_mask, valid_count = grid
        horizon_steps = (request.horizon_seconds + staleness) // INTERVAL_SECONDS
        return latest, values, valid_mask, valid_count, staleness, horizon_steps

    def _build_forecast(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        latest: HistoryPoint,
        context_len: int,
        valid_count: int,
        staleness: int,
        horizon_steps: int,
        q_matrix: NDArray[np.float64],
    ) -> Forecast | None:
        if q_matrix.ndim != 2 or q_matrix.shape[0] != len(NATIVE_QUANTILES) or q_matrix.shape[1] < horizon_steps:
            raise RuntimeError(f"Backend returned invalid quantile shape {q_matrix.shape}")
        step_q = np.asarray(q_matrix[:, horizon_steps - 1], dtype=np.float64)
        if not bool(np.isfinite(step_q).all()):
            return None
        sorted_q = np.sort(step_q)
        pred_unit, tail_extrap = extrapolate_toto_quantile(sorted_q, request.target_quantile, self._config.tail_df)
        scale = float(latest.active_entities) if self._config.normalize_by_active_entities else 1.0
        metadata = _build_toto_metadata(
            self._config, latest, staleness, context_len, valid_count, sorted_q, scale, tail_extrap,
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_unit * scale, self._spec.name, self._spec.version, metadata=metadata,
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        prepared = self._prepare_item(context, request)
        if prepared is None:
            return None
        latest, values, valid_mask, valid_count, staleness, horizon_steps = prepared
        q_matrix = self._backend.predict_quantiles(
            values, valid_mask, horizon_steps=horizon_steps, checkpoint_id=self._config.checkpoint_id,
            device=self._config.device, decode_block_size=self._config.decode_block_size,
        )
        return self._build_forecast(context, request, latest, int(values.size), valid_count, staleness, horizon_steps, q_matrix)

    def predict_batch(
        self, items: Sequence[tuple[ForecastContext, ForecastRequest]]
    ) -> list[Forecast | None]:
        if not items:
            return []
        results: list[Forecast | None] = [None] * len(items)
        by_horizon: dict[int, list[tuple[int, ForecastContext, ForecastRequest, HistoryPoint, NDArray[np.float32], NDArray[np.bool_], int, int]]] = {}
        for idx, (context, request) in enumerate(items):
            prepared = self._prepare_item(context, request)
            if prepared is None:
                continue
            latest, values, valid_mask, valid_count, staleness, horizon_steps = prepared
            by_horizon.setdefault(horizon_steps, []).append(
                (idx, context, request, latest, values, valid_mask, valid_count, staleness)
            )
        for horizon_steps, group in by_horizon.items():
            q_batch = self._backend.predict_quantiles_batch(
                [(g[4], g[5]) for g in group], horizon_steps=horizon_steps, checkpoint_id=self._config.checkpoint_id,
                device=self._config.device, decode_block_size=self._config.decode_block_size,
            )
            for g, q_mat in zip(group, q_batch):
                results[g[0]] = self._build_forecast(g[1], g[2], g[3], int(g[4].size), g[6], g[7], horizon_steps, q_mat)
        return results


class TotoCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return TOTO_MODEL_NAME

    @property
    def model_version(self) -> str:
        return TOTO_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return TOTO_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, TotoForecaster):
            raise TypeError(f"Expected TotoForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": TOTO_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> TotoForecaster:
        if manifest.format_version != TOTO_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != TOTO_FORMAT_VERSION:
            raise ValueError(f"Invalid TotoForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict) or set(raw_cfg) != CONFIG_KEYS:
            raise ValueError(f"Invalid TotoConfig payload keys: {raw_cfg!r}")
        return TotoForecaster(TotoConfig.from_dict(raw_cfg))


def _build_toto(params: Mapping[str, object]) -> Forecaster:
    return TotoForecaster(TotoConfig.from_dict(params))


REGISTRATION = DirectForecasterRegistration(
    spec=TotoForecaster().spec,
    factory=_build_toto,
    codecs=(TotoCodec(),),
)
