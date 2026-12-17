from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

from forecast_common.validation import require_finite_float, require_non_empty_str, require_non_neg_int, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.base import validate_param_keys
from forecasting.baselines._flowstate_backend import FLOWSTATE_DEFAULT_MODEL_ID
from forecasting.models import require_aligned_span

FLOWSTATE_MODEL_NAME = "flowstate_r1"
FLOWSTATE_MODEL_VERSION = "1"
FLOWSTATE_FORMAT_VERSION = "1"
FLOWSTATE_MAX_CONTEXT_STEPS = 4096
FLOWSTATE_DEFAULT_CONTEXT_STEPS = 512
FLOWSTATE_DEFAULT_SCALE_FACTOR = 24.0 / (86400 // INTERVAL_SECONDS)
FLOWSTATE_MIN_TAIL_DF = 3.5
FLOWSTATE_MAX_TAIL_DF = 30.0
FLOWSTATE_DEFAULT_TAIL_DF = 15.0


@dataclass(frozen=True)
class FlowStateConfig:

    model_id: str = FLOWSTATE_DEFAULT_MODEL_ID
    revision: str | None = None
    context_steps: int = FLOWSTATE_DEFAULT_CONTEXT_STEPS
    min_valid_steps: int = 24
    max_staleness_seconds: int = 3600
    max_missing_fraction: float = 0.25
    max_gap_steps: int = 12
    normalize_by_active_entities: bool = True
    scale_factor: float = FLOWSTATE_DEFAULT_SCALE_FACTOR
    tail_df: float = FLOWSTATE_DEFAULT_TAIL_DF
    device: str = "cpu"

    def __post_init__(self) -> None:
        self._validate_runtime_fields()
        self._validate_grid_fields()
        self._validate_statistical_fields()

    def _validate_runtime_fields(self) -> None:
        require_non_empty_str(self.model_id, "model_id", trimmed=True)
        if self.revision is not None:
            require_non_empty_str(self.revision, "revision", trimmed=True)
        require_non_empty_str(self.device, "device", trimmed=True)
        if not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(f"normalize_by_active_entities must be bool, got {self.normalize_by_active_entities!r}")

    def _validate_grid_fields(self) -> None:
        ctx = require_pos_int(self.context_steps, "context_steps")
        if ctx < 12 or ctx > FLOWSTATE_MAX_CONTEXT_STEPS:
            raise ValueError(f"context_steps must be in [12, {FLOWSTATE_MAX_CONTEXT_STEPS}], got {ctx!r}")
        min_v = require_pos_int(self.min_valid_steps, "min_valid_steps")
        if min_v < 2 or min_v > ctx:
            raise ValueError(f"min_valid_steps must be in [2, {ctx}], got {min_v!r}")
        stale = require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        if stale > ctx * INTERVAL_SECONDS:
            raise ValueError("max_staleness_seconds must be <= context_steps * 300")
        require_non_neg_int(self.max_gap_steps, "max_gap_steps")

    def _validate_statistical_fields(self) -> None:
        miss = require_finite_float(self.max_missing_fraction, "max_missing_fraction")
        if not (0.0 <= miss < 1.0):
            raise ValueError(f"max_missing_fraction must be in [0, 1), got {miss!r}")
        sf = require_finite_float(self.scale_factor, "scale_factor")
        if sf <= 0.0:
            raise ValueError(f"scale_factor must be > 0, got {sf!r}")
        df = require_finite_float(self.tail_df, "tail_df")
        if not (FLOWSTATE_MIN_TAIL_DF <= df <= FLOWSTATE_MAX_TAIL_DF):
            raise ValueError(f"tail_df must be in [{FLOWSTATE_MIN_TAIL_DF}, {FLOWSTATE_MAX_TAIL_DF}], got {df!r}")
        object.__setattr__(self, "max_missing_fraction", miss)
        object.__setattr__(self, "scale_factor", sf)
        object.__setattr__(self, "tail_df", df)

    @property
    def lookback_seconds(self) -> int:
        return self.context_steps * INTERVAL_SECONDS

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> FlowStateConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"FlowStateConfig data must be a mapping, got {type(data).__name__}")
        expected = {f.name for f in fields(cls)}
        keys = set(data)
        if keys != expected:
            missing, extra = sorted(expected - keys), sorted(keys - expected)
            raise ValueError(f"Invalid FlowStateConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


FLOWSTATE_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(FlowStateConfig))


def resolve_flowstate_config(config: FlowStateConfig | None, overrides: Mapping[str, object]) -> FlowStateConfig:
    if config is not None and not isinstance(config, FlowStateConfig):
        raise TypeError(f"config must be FlowStateConfig, got {type(config).__name__}")
    base = config if config is not None else FlowStateConfig()
    if not overrides:
        return base
    validate_param_keys(overrides, FLOWSTATE_CONFIG_KEYS, FLOWSTATE_MODEL_NAME)
    merged = base.to_dict()
    merged.update(overrides)
    return FlowStateConfig.from_dict(merged)
