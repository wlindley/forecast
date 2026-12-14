from __future__ import annotations

import pathlib
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from forecast_data import ObjectStore
from forecasting.base import (
    Forecaster,
    TrainableForecaster,
    validate_fit_inputs,
    validate_predict_inputs,
)
from forecasting.baselines.chronos2 import Chronos2Backend, Chronos2InferenceRequest
from forecasting.baselines.chronos3 import Chronos3Backend
from forecasting.baselines.flowstate import FLOWSTATE_QUANTILES, FlowStateBackend
from forecasting.baselines.timestral import (
    TIMESTRAL_QUANTILE_LEVELS,
    TimestralBackend,
    TimestralInferenceInput,
    TimestralQuantileForecast,
)
from forecasting.baselines.toto import NATIVE_QUANTILES, TotoBackend
from forecasting.models import (
    Forecast,
    ForecastContext,
    ForecasterSpec,
    ForecastRequest,
    HistorySpec,
)


class DummyForecaster(Forecaster):

    def __init__(self, name: str = "dummy", version: str = "1") -> None:
        self._spec = ForecasterSpec(name, version, HistorySpec(300))

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        return None


class StubConstantForecaster(Forecaster):

    def __init__(self, value_kw: float = 50.0, *, lookback_seconds: int = 3600, name: str = "stub_const") -> None:
        self._value_kw = value_kw
        self._spec = ForecasterSpec(name, "1", HistorySpec(lookback_seconds))
        self.seen_as_of: list[int] = []

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        self.seen_as_of.append(context.as_of_utc)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            self._value_kw, self._spec.name, self._spec.version,
        )


class StubOffsetForecaster(Forecaster):

    def __init__(
        self,
        name: str,
        *,
        offset_kw: float = 0.0,
        scale_mult: float = 1.0,
        lookback_seconds: int = 3600,
        abstain_origins: frozenset[int] = frozenset(),
        abstain_all: bool = False,
        seen_as_of: list[tuple[int, int]] | None = None,
    ) -> None:
        self._offset_kw = float(offset_kw)
        self._scale_mult = float(scale_mult)
        self._abstain_origins = abstain_origins
        self._abstain_all = abstain_all
        self._seen_as_of = seen_as_of
        self._spec = ForecasterSpec(name, "1", HistorySpec(lookback_seconds))

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        if self._seen_as_of is not None:
            max_pt = max((p.timestamp_utc for p in context.target.points), default=-1)
            self._seen_as_of.append((request.origin_utc, max_pt))
        if self._abstain_all or request.origin_utc in self._abstain_origins:
            return None
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        pred = latest.load_kw * self._scale_mult + self._offset_kw
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds,
            request.target_quantile, pred, self._spec.name, self._spec.version,
        )


class DummyTrainableForecaster(TrainableForecaster):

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
        training_contexts: Sequence[ForecastContext],
        *,
        horizon_seconds: int,
        target_quantile: float = 0.999,
    ) -> Forecaster:
        validate_fit_inputs(training_contexts, horizon_seconds=horizon_seconds, target_quantile=target_quantile)
        return DummyForecaster()


class FakeObjectStore(ObjectStore):

    def __init__(self, initial: Mapping[str, bytes] | None = None, *, fail_ls: Exception | None = None) -> None:
        self.objects: dict[str, bytes] = dict(initial or {})
        self.calls: list[tuple[str, str, str]] = []
        self.fail_ls = fail_ls

    def cp(self, src: str | pathlib.Path, dst: str | pathlib.Path) -> None:
        src_s, dst_s = str(src), str(dst)
        self.calls.append(("cp", src_s, dst_s))
        if src_s.startswith("gs://") and not dst_s.startswith("gs://"):
            if src_s not in self.objects:
                raise subprocess.CalledProcessError(1, ["gcloud", "storage", "cp", src_s], stderr="matched no objects")
            pathlib.Path(dst_s).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(dst_s).write_bytes(self.objects[src_s])
        elif not src_s.startswith("gs://") and dst_s.startswith("gs://"):
            self.objects[dst_s] = pathlib.Path(src_s).read_bytes()
        else:
            raise ValueError(f"FakeObjectStore.cp expects one local and one gs:// path: {src_s!r} -> {dst_s!r}")

    def rsync(self, src: str | pathlib.Path, dst: str | pathlib.Path, *, delete_unmatched: bool = False) -> None:
        src_s, dst_s = str(src), str(dst)
        self.calls.append(("rsync", src_s, dst_s))
        if dst_s.startswith("gs://") and not src_s.startswith("gs://"):
            prefix = dst_s.rstrip("/") + "/"
            src_dir = pathlib.Path(src_s)
            uploaded: set[str] = set()
            if src_dir.is_dir():
                for path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
                    key = f"{prefix}{path.relative_to(src_dir).as_posix()}"
                    self.objects[key] = path.read_bytes()
                    uploaded.add(key)
            if delete_unmatched:
                for key in [k for k in self.objects if k.startswith(prefix) and k not in uploaded]:
                    del self.objects[key]
            return
        if src_s.startswith("gs://") and not dst_s.startswith("gs://"):
            prefix = src_s.rstrip("/") + "/"
            dst_dir = pathlib.Path(dst_s)
            dst_dir.mkdir(parents=True, exist_ok=True)
            for key, data in sorted(self.objects.items()):
                if key.startswith(prefix):
                    target = dst_dir / key[len(prefix):]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            return
        raise ValueError(f"FakeObjectStore.rsync expects one local and one gs:// path: {src_s!r} -> {dst_s!r}")

    def ls(self, remote_prefix: str) -> tuple[str, ...]:
        self.calls.append(("ls", remote_prefix, ""))
        if self.fail_ls is not None:
            raise self.fail_ls
        if remote_prefix in self.objects:
            return (remote_prefix,)
        prefix = remote_prefix.rstrip("/") + "/"
        found: set[str] = set()
        for key in self.objects:
            if key.startswith(prefix):
                rest = key[len(prefix):]
                found.add(f"{prefix}{rest.split('/', 1)[0]}/" if "/" in rest else key)
        return tuple(sorted(found))


class FakeChronos2Backend(Chronos2Backend):

    def __init__(
        self,
        *,
        predict_fn: Callable[[Chronos2InferenceRequest], NDArray[np.float64]] | None = None,
        spread: float = 10.0,
        tail_df: float = 4.5,
    ) -> None:
        self._predict_fn = predict_fn
        self._spread = spread
        self._tail_df = tail_df
        self.requests: list[Chronos2InferenceRequest] = []

    def predict_quantiles(self, request: Chronos2InferenceRequest) -> NDArray[np.float64]:
        self.requests.append(request)
        if self._predict_fn is not None:
            return self._predict_fn(request)
        finite = request.target[np.isfinite(request.target)]
        anchor = float(finite[-1]) if finite.size else 0.0
        offsets = np.asarray([float(stats.t.ppf(q, self._tail_df)) * self._spread for q in request.quantile_levels], dtype=np.float64)
        steps = np.arange(1, request.prediction_length + 1, dtype=np.float64)[:, None]
        return anchor + offsets[None, :] * (1.0 + 0.01 * (steps - 1.0))


@dataclass(frozen=True)
class Chronos3Call:

    target: NDArray[np.float64]
    past_covariates: dict[str, NDArray[np.float64]]
    future_covariates: dict[str, NDArray[np.float64]]
    prediction_length: int
    quantile_levels: tuple[float, ...]


Chronos3Handler = Callable[
    [
        NDArray[np.float64],
        Mapping[str, NDArray[np.float64]],
        Mapping[str, NDArray[np.float64]],
        int,
        tuple[float, ...],
    ],
    NDArray[np.float64],
]


class FakeChronos3Backend(Chronos3Backend):

    def __init__(self, handler: Chronos3Handler | None = None) -> None:
        self._handler = handler
        self.calls: list[Chronos3Call] = []

    def predict_quantiles(
        self,
        target: NDArray[np.float64],
        past_covariates: Mapping[str, NDArray[np.float64]],
        future_covariates: Mapping[str, NDArray[np.float64]],
        *,
        prediction_length: int,
        quantile_levels: tuple[float, ...],
    ) -> NDArray[np.float64]:
        self.calls.append(
            Chronos3Call(
                target=target.copy(),
                past_covariates={k: v.copy() for k, v in past_covariates.items()},
                future_covariates={k: v.copy() for k, v in future_covariates.items()},
                prediction_length=prediction_length,
                quantile_levels=quantile_levels,
            )
        )
        if self._handler is not None:
            return self._handler(target, past_covariates, future_covariates, prediction_length, quantile_levels)
        valid = target[~np.isnan(target)]
        base = float(valid[-1]) if valid.size else 0.0
        steps = np.arange(1, prediction_length + 1, dtype=np.float64)[:, None]
        quants = np.array(quantile_levels, dtype=np.float64)[None, :]
        return base + 0.5 * steps + 10.0 * quants


@dataclass(frozen=True)
class TotoBackendCall:

    values: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    horizon_steps: int
    checkpoint_id: str
    device: str
    decode_block_size: int | None


class FakeTotoBackend(TotoBackend):

    def __init__(
        self,
        *,
        fixed_quantiles: NDArray[np.float64] | None = None,
        quantiles_fn: Callable[[NDArray[np.float32], NDArray[np.bool_], int], NDArray[np.float64]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[TotoBackendCall] = []
        self._fixed_quantiles = fixed_quantiles
        self._quantiles_fn = quantiles_fn
        self._error = error

    def predict_quantiles(
        self,
        values: NDArray[np.float32],
        valid_mask: NDArray[np.bool_],
        *,
        horizon_steps: int,
        checkpoint_id: str,
        device: str,
        decode_block_size: int | None,
    ) -> NDArray[np.float64]:
        self.calls.append(
            TotoBackendCall(
                values=values.copy(),
                valid_mask=valid_mask.copy(),
                horizon_steps=horizon_steps,
                checkpoint_id=checkpoint_id,
                device=device,
                decode_block_size=decode_block_size,
            )
        )
        if self._error is not None:
            raise self._error
        if self._quantiles_fn is not None:
            return self._quantiles_fn(values, valid_mask, horizon_steps)
        if self._fixed_quantiles is not None:
            arr = np.asarray(self._fixed_quantiles, dtype=np.float64)
            if arr.ndim == 1:
                return np.repeat(arr[:, None], horizon_steps, axis=1)
            return arr.copy()
        valid_vals = values[valid_mask]
        anchor = float(valid_vals[-1]) if valid_vals.size else 0.0
        offsets = np.linspace(-4.0, 4.0, len(NATIVE_QUANTILES), dtype=np.float64)
        return np.repeat((anchor + offsets)[:, None], horizon_steps, axis=1)


class FakeFlowStateBackend(FlowStateBackend):

    def __init__(
        self,
        *,
        quantiles: tuple[float, ...] = FLOWSTATE_QUANTILES,
        offsets: tuple[float, ...] | None = None,
        scale: float = 1.0,
        return_none: bool = False,
        custom_fn: Callable[[NDArray[np.float64], int, float], tuple[tuple[float, ...], NDArray[np.float64]] | None] | None = None,
    ) -> None:
        self._quantiles = quantiles
        self._offsets = offsets
        self._scale = float(scale)
        self._return_none = return_none
        self._custom_fn = custom_fn
        self.calls: list[tuple[NDArray[np.float64], int, float]] = []

    def predict_quantiles(
        self, values: NDArray[np.float64], *, horizon_steps: int, scale_factor: float
    ) -> tuple[tuple[float, ...], NDArray[np.float64]] | None:
        self.calls.append((values.copy(), horizon_steps, scale_factor))
        if self._custom_fn is not None:
            return self._custom_fn(values, horizon_steps, scale_factor)
        if self._return_none:
            return None
        base = float(values[-1])
        if self._offsets is not None:
            return self._quantiles, np.asarray([base + o for o in self._offsets], dtype=np.float64)
        offs = np.asarray([(q - 0.5) * 10.0 * self._scale for q in self._quantiles], dtype=np.float64)
        return self._quantiles, base + offs


class FakeTimestralBackend(TimestralBackend):

    def __init__(
        self,
        *,
        fixed_values: tuple[float, ...] | None = None,
        quantile_levels: tuple[float, ...] = TIMESTRAL_QUANTILE_LEVELS,
        spread: float = 10.0,
        response_fn: Callable[[TimestralInferenceInput], TimestralQuantileForecast] | None = None,
    ) -> None:
        self.calls: list[TimestralInferenceInput] = []
        self._fixed_values = fixed_values
        self._quantile_levels = quantile_levels
        self._spread = float(spread)
        self._response_fn = response_fn

    def predict_quantiles(self, inputs: TimestralInferenceInput) -> TimestralQuantileForecast:
        self.calls.append(inputs)
        if self._response_fn is not None:
            return self._response_fn(inputs)
        if self._fixed_values is not None:
            return TimestralQuantileForecast(self._quantile_levels, self._fixed_values)
        finite = inputs.context_values[np.isfinite(inputs.context_values)]
        center = float(finite[-1]) if finite.size else 0.0
        vals = tuple(center + self._spread * (q - 0.5) * 2.0 for q in self._quantile_levels)
        return TimestralQuantileForecast(self._quantile_levels, vals)
