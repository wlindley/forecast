"""Trivial persistence baseline forecaster and versioned JSON codec.

User docs:
    Construct `PersistenceForecaster(max_staleness_seconds=3600)` to emit the
    latest non-missing `load_kw` reading within `max_staleness_seconds` of
    `request.origin_utc` (surviving minor missing ticks/poll lag), or `None`
    when no valid observation exists in that window. Persist with
    `PersistenceCodec` via `ForecasterStore`.

Maintainer docs:
    Depends only on stdlib, `forecast_data`, `forecasting.models`, and
    `forecasting.base`. Requests `lookback_seconds = max_staleness_seconds + 300`
    so `max_staleness_seconds == 0` includes `[origin_utc]` and a reading at
    exact staleness `== max_staleness_seconds` is always fetched.
"""
from __future__ import annotations

from collections.abc import Mapping
import json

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
    HistorySpec,
    require_aligned_span,
)

PERSISTENCE_MODEL_NAME = "persistence"
PERSISTENCE_MODEL_VERSION = "1"
PERSISTENCE_FORMAT_VERSION = "1"


class PersistenceForecaster(Forecaster):
    """Stateless baseline predicting the latest valid load within `max_staleness_seconds`."""

    def __init__(self, max_staleness_seconds: int = 3600) -> None:
        self._max_staleness_seconds = require_aligned_span(
            max_staleness_seconds, "max_staleness_seconds", allow_zero=True
        )
        # Include the origin slot itself so staleness == max_staleness_seconds is always in-window.
        self._spec = ForecasterSpec(
            name=PERSISTENCE_MODEL_NAME,
            version=PERSISTENCE_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._max_staleness_seconds + INTERVAL_SECONDS),
            description="Predicts the latest non-missing observation within max_staleness_seconds.",
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def max_staleness_seconds(self) -> int:
        return self._max_staleness_seconds

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._max_staleness_seconds:
            return None
        return Forecast(
            series=context.series,
            origin_utc=request.origin_utc,
            horizon_seconds=request.horizon_seconds,
            target_quantile=request.target_quantile,
            predicted_kw=latest.load_kw,
            model_name=self._spec.name,
            model_version=self._spec.version,
            metadata=(("source_timestamp_utc", str(latest.timestamp_utc)), ("staleness_seconds", str(staleness))),
        )


class PersistenceCodec(ForecasterCodec):
    """Versioned UTF-8 JSON codec for `PersistenceForecaster` (never pickle)."""

    @property
    def model_name(self) -> str:
        return PERSISTENCE_MODEL_NAME

    @property
    def model_version(self) -> str:
        return PERSISTENCE_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return PERSISTENCE_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, PersistenceForecaster):
            raise TypeError(f"Expected PersistenceForecaster, got {type(forecaster).__name__}")
        return json.dumps({"max_staleness_seconds": forecaster.max_staleness_seconds}, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> PersistenceForecaster:
        del manifest
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or "max_staleness_seconds" not in data:
            raise ValueError(f"Invalid PersistenceForecaster payload: {data!r}")
        return PersistenceForecaster(max_staleness_seconds=data["max_staleness_seconds"])


_PARAM_KEYS = frozenset({"max_staleness_seconds"})


def _build_persistence(params: Mapping[str, object]) -> Forecaster:
    validate_param_keys(params, _PARAM_KEYS, PERSISTENCE_MODEL_NAME)
    return PersistenceForecaster(**params)  # type: ignore[arg-type]


REGISTRATION = DirectForecasterRegistration(
    spec=PersistenceForecaster().spec,
    factory=_build_persistence,
    codecs=(PersistenceCodec(),),
)
