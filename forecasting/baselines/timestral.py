from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
import json

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import DirectForecasterRegistration, Forecaster, ForecasterCodec, validate_predict_inputs
from forecasting.baselines._timestral_backend import (
    TorchTimestralBackend,
    extract_horizon_quantiles,
)
from forecasting.baselines._timestral_math import (
    MAX_CONTEXT_STEPS,
    TAIL_METHODS,
    TIMESTRAL_QUANTILE_LEVELS,
    TimestralBackend,
    TimestralInferenceInput,
    TimestralQuantileForecast,
    build_calendar_covariates,
    build_past_covariates,
    extract_target_quantile,
    materialize_context_grid,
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

TIMESTRAL_MODEL_NAME = "timestral_28m"
TIMESTRAL_MODEL_VERSION = "1"
TIMESTRAL_FORMAT_VERSION = "1"

DEFAULT_MODEL_ID = "mistralai/Timestral-28M"
TIMESTRAL_5M_MODEL_ID = "mistralai/Timestral-5M"
DEFAULT_CONTEXT_STEPS = 512
DEFAULT_LOOKBACK_SECONDS = DEFAULT_CONTEXT_STEPS * INTERVAL_SECONDS
DEFAULT_TIMESTRAL_BATCH_SIZE = 8
DEFAULT_MAX_STALENESS_SECONDS = 3_600
DEFAULT_MIN_VALID_POINTS = 32
DEFAULT_NORMALIZE_BY_ACTIVE_ENTITIES = True
DEFAULT_USE_CALENDAR_COVARIATES = True
DEFAULT_TAIL_METHOD = "student_t"
DEFAULT_STUDENT_T_DF = 4.5
DEFAULT_DEVICE = "cpu"
DEFAULT_LOCAL_FILES_ONLY = False


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


@dataclass(frozen=True)
class TimestralConfig:

    model_id: str = DEFAULT_MODEL_ID
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS
    max_staleness_seconds: int = DEFAULT_MAX_STALENESS_SECONDS
    min_valid_points: int = DEFAULT_MIN_VALID_POINTS
    normalize_by_active_entities: bool = DEFAULT_NORMALIZE_BY_ACTIVE_ENTITIES
    use_calendar_covariates: bool = DEFAULT_USE_CALENDAR_COVARIATES
    tail_method: str = DEFAULT_TAIL_METHOD
    student_t_df: float = DEFAULT_STUDENT_T_DF
    device: str = DEFAULT_DEVICE
    local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", require_non_empty_str(self.model_id, "model_id", trimmed=True))
        require_aligned_span(self.lookback_seconds, "lookback_seconds", allow_zero=False)
        require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        require_pos_int(self.min_valid_points, "min_valid_points")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        _require_bool(self.use_calendar_covariates, "use_calendar_covariates")
        _require_bool(self.local_files_only, "local_files_only")
        if not isinstance(self.tail_method, str) or self.tail_method not in TAIL_METHODS:
            raise ValueError(f"tail_method must be one of {sorted(TAIL_METHODS)}, got {self.tail_method!r}")
        df = require_finite_float(self.student_t_df, "student_t_df")
        if df <= 1.0:
            raise ValueError(f"student_t_df must be > 1.0, got {df!r}")
        object.__setattr__(self, "student_t_df", df)
        object.__setattr__(self, "device", require_non_empty_str(self.device, "device", trimmed=True))

    @property
    def lookback_steps(self) -> int:
        return self.lookback_seconds // INTERVAL_SECONDS

    @property
    def effective_lookback_steps(self) -> int:
        return min(self.lookback_steps, MAX_CONTEXT_STEPS)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TimestralConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid TimestralConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(TimestralConfig))


def _resolve_config(config: TimestralConfig | None, overrides: Mapping[str, object]) -> TimestralConfig:
    if config is not None and not isinstance(config, TimestralConfig):
        raise TypeError(f"config must be TimestralConfig, got {type(config).__name__}")
    base = config if config is not None else TimestralConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown TimestralConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return TimestralConfig.from_dict(merged)


def _build_metadata(
    cfg: TimestralConfig, n_steps: int, valid: int, staleness: int,
    extrapolated: bool, scale_entities: int | None, q50: float, q95: float, q99: float,
) -> tuple[tuple[str, str], ...]:
    return (
        ("model_id", cfg.model_id),
        ("context_steps", str(n_steps)),
        ("valid_points", str(valid)),
        ("staleness_seconds", str(staleness)),
        ("tail_method", cfg.tail_method),
        ("tail_extrapolated", "true" if extrapolated else "false"),
        ("scale_active_entities", str(scale_entities) if scale_entities is not None else "none"),
        ("q50", f"{q50:.6f}"),
        ("q95", f"{q95:.6f}"),
        ("q99", f"{q99:.6f}"),
    )


class TimestralForecaster(Forecaster):

    def __init__(
        self, config: TimestralConfig | None = None, *, backend: TimestralBackend | None = None, **overrides: object
    ) -> None:
        self._config = _resolve_config(config, overrides)
        if backend is not None and not isinstance(backend, TimestralBackend):
            raise TypeError(f"backend must implement TimestralBackend, got {type(backend).__name__}")
        self._backend: TimestralBackend = backend if backend is not None else TorchTimestralBackend()
        self._spec = ForecasterSpec(
            name=TIMESTRAL_MODEL_NAME,
            version=TIMESTRAL_MODEL_VERSION,
            history=HistorySpec(lookback_seconds=self._config.effective_lookback_steps * INTERVAL_SECONDS),
            description=(
                "Zero-shot Timestral TSFM probabilistic forecaster with heavy-tailed upper-tail "
                "extrapolation (code Apache-2.0; Mistral weights under Modified MIT license)."
            ),
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> TimestralConfig:
        return self._config

    def _build_inference_input(
        self, context: ForecastContext, request: ForecastRequest
    ) -> tuple[TimestralInferenceInput, int, int, int] | None:
        latest = context.target.latest_valid
        if latest is None or latest.load_kw is None:
            return None
        staleness = request.origin_utc - latest.timestamp_utc
        if staleness > self._config.max_staleness_seconds:
            return None
        grid_start, ctx_vals, valid_count = materialize_context_grid(
            context, self._config.effective_lookback_steps, self._config.normalize_by_active_entities
        )
        if ctx_vals.size == 0 or valid_count < self._config.min_valid_points:
            return None
        pred_len = (request.target_utc - context.as_of_utc) // INTERVAL_SECONDS
        known = (
            build_calendar_covariates(grid_start, ctx_vals.size + pred_len, context.timezone)
            if self._config.use_calendar_covariates
            else None
        )
        past = build_past_covariates(context, grid_start, ctx_vals.size)
        inputs = TimestralInferenceInput(
            self._config.model_id, ctx_vals, pred_len, known, past, self._config.device, self._config.local_files_only
        )
        return inputs, valid_count, staleness, latest.active_entities

    @property
    def preferred_batch_size(self) -> int:
        return DEFAULT_TIMESTRAL_BATCH_SIZE

    def _build_forecast(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        inputs: TimestralInferenceInput,
        valid_count: int,
        staleness: int,
        latest_entities: int,
        q_fc: TimestralQuantileForecast,
    ) -> Forecast:
        raw_pred, extrap, q50, q95, q99 = extract_target_quantile(
            q_fc, request.target_quantile, tail_method=self._config.tail_method, student_t_df=self._config.student_t_df
        )
        scale = latest_entities if self._config.normalize_by_active_entities else None
        pred_kw = raw_pred * scale if scale is not None else raw_pred
        meta = _build_metadata(
            self._config, inputs.context_values.size, valid_count, staleness, extrap, scale, q50, q95, q99
        )
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            pred_kw, self._spec.name, self._spec.version, metadata=meta,
        )

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        prepared = self._build_inference_input(context, request)
        if prepared is None:
            return None
        inputs, valid_count, staleness, latest_entities = prepared
        q_fc = self._backend.predict_quantiles(inputs)
        return self._build_forecast(context, request, inputs, valid_count, staleness, latest_entities, q_fc)

    def predict_batch(
        self, items: Sequence[tuple[ForecastContext, ForecastRequest]]
    ) -> list[Forecast | None]:
        if not items:
            return []
        results: list[Forecast | None] = [None] * len(items)
        valid: list[tuple[int, ForecastContext, ForecastRequest, TimestralInferenceInput, int, int, int]] = []
        for idx, (context, request) in enumerate(items):
            validate_predict_inputs(context, request)
            prepared = self._build_inference_input(context, request)
            if prepared is not None:
                inputs, valid_count, staleness, latest_entities = prepared
                valid.append((idx, context, request, inputs, valid_count, staleness, latest_entities))
        if not valid:
            return results
        q_batch = self._backend.predict_quantiles_batch([v[3] for v in valid])
        for (idx, context, request, inputs, valid_count, staleness, latest_entities), q_fc in zip(valid, q_batch):
            results[idx] = self._build_forecast(context, request, inputs, valid_count, staleness, latest_entities, q_fc)
        return results


class TimestralCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return TIMESTRAL_MODEL_NAME

    @property
    def model_version(self) -> str:
        return TIMESTRAL_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return TIMESTRAL_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, TimestralForecaster):
            raise TypeError(f"Expected TimestralForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": TIMESTRAL_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> TimestralForecaster:
        if manifest.format_version != TIMESTRAL_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != TIMESTRAL_FORMAT_VERSION:
            raise ValueError(f"Invalid TimestralForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict) or set(raw_cfg) != _CONFIG_KEYS:
            raise ValueError(f"Invalid TimestralConfig payload keys: {raw_cfg!r}")
        return TimestralForecaster(TimestralConfig.from_dict(raw_cfg))


def _build_timestral(params: Mapping[str, object]) -> Forecaster:
    return TimestralForecaster(_resolve_config(None, params)) if params else TimestralForecaster()


REGISTRATION = DirectForecasterRegistration(
    spec=TimestralForecaster().spec,
    factory=_build_timestral,
    codecs=(TimestralCodec(),),
)
