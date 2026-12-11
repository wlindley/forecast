"""Shared domain-ABC test doubles for `forecasting` unit tests.

User docs:
    Import `DummyForecaster` and `DummyTrainableForecaster` in unit tests that
    exercise `Forecaster` / `TrainableForecaster` ABC contracts or
    `ForecasterRegistry` without concrete model dependencies.

Maintainer docs:
    Keep doubles minimal and strictly faithful to `forecasting.base` ABCs.
"""
from __future__ import annotations

from forecasting.base import (
    Forecaster,
    TrainableForecaster,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.models import (
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
)


class DummyForecaster(Forecaster):
    """Minimal `Forecaster` ABC double for contract and registry tests."""

    def __init__(self, name: str = "dummy", version: str = "1") -> None:
        self._spec = ForecasterSpec(name, version, HistorySpec(300))

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None


class DummyTrainableForecaster(TrainableForecaster):
    """Minimal `TrainableForecaster` ABC double for contract and registry tests."""

    def __init__(self, name: str = "trainable_dummy", version: str = "1") -> None:
        self._spec = ForecasterSpec(name, version, HistorySpec(300))
        self._train_history = HistorySpec(3600)

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def train_history(self) -> HistorySpec:
        return self._train_history

    def fit(
        self,
        training_context: ForecastContext,
        *,
        horizon_seconds: int,
        target_quantile: float = 0.999,
    ) -> Forecaster:
        validate_fit_inputs(training_context, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        return DummyForecaster()
