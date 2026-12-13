from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import json

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import DirectForecasterRegistration, Forecaster, ForecasterCodec, validate_predict_inputs
from forecasting.baselines._timestral_backend import (
    LazyTimestralBackend,
    extract_horizon_quantiles,
    timestral_dependencies_available,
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
DEFAULT_LOOKBACK_SECONDS = 28 * 86_400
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
