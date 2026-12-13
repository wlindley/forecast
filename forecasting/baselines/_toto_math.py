from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import re

import numpy as np
from numpy.typing import NDArray
from scipy import special

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int
from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._toto_backend import NATIVE_QUANTILES
from forecasting.models import HistoryPoint, require_aligned_span

DEFAULT_CHECKPOINT_ID = "Datadog/Toto-2.0-22m"
MAX_CONTEXT_STEPS = 4096
DEFAULT_CONTEXT_STEPS = 4096
DEFAULT_MAX_STALENESS_SECONDS = 3600
DEFAULT_MIN_VALID_POINTS = 12
DEFAULT_TAIL_DF = 4.0

_MIN_TAIL_DF = 2.0
_MAX_TAIL_DF = 30.0
_DEVICE_RE = re.compile(r"^(cpu|mps|cuda(:\d+)?)$")


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def _validate_checkpoint_id(value: object) -> str:
    text = require_non_empty_str(value, "checkpoint_id", trimmed=True)
    if any(ch.isspace() or ord(ch) < 32 for ch in text):
        raise ValueError(f"checkpoint_id must not contain whitespace or control characters, got {value!r}")
    return text


def _validate_device(value: object) -> str:
    text = require_non_empty_str(value, "device", trimmed=True)
    if not _DEVICE_RE.match(text):
        raise ValueError(f"device must be 'cpu', 'mps', 'cuda', or 'cuda:<idx>', got {value!r}")
    return text


@dataclass(frozen=True)
class TotoConfig:

    checkpoint_id: str = DEFAULT_CHECKPOINT_ID
    context_steps: int = DEFAULT_CONTEXT_STEPS
    max_staleness_seconds: int = DEFAULT_MAX_STALENESS_SECONDS
    min_valid_points: int = DEFAULT_MIN_VALID_POINTS
    normalize_by_active_entities: bool = True
    tail_df: float = DEFAULT_TAIL_DF
    device: str = "cpu"
    decode_block_size: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "checkpoint_id", _validate_checkpoint_id(self.checkpoint_id))
        steps = require_pos_int(self.context_steps, "context_steps")
        if steps < 2 or steps > MAX_CONTEXT_STEPS:
            raise ValueError(f"context_steps must be in [2, {MAX_CONTEXT_STEPS}], got {steps}")
        require_aligned_span(self.max_staleness_seconds, "max_staleness_seconds", allow_zero=True)
        min_pts = require_pos_int(self.min_valid_points, "min_valid_points")
        if min_pts < 2 or min_pts > steps:
            raise ValueError(f"min_valid_points must be in [2, {steps}], got {min_pts}")
        _require_bool(self.normalize_by_active_entities, "normalize_by_active_entities")
        df = require_finite_float(self.tail_df, "tail_df")
        if not (_MIN_TAIL_DF < df <= _MAX_TAIL_DF):
            raise ValueError(f"tail_df must be in ({_MIN_TAIL_DF}, {_MAX_TAIL_DF}], got {df!r}")
        object.__setattr__(self, "tail_df", df)
        object.__setattr__(self, "device", _validate_device(self.device))
        if self.decode_block_size is not None:
            require_pos_int(self.decode_block_size, "decode_block_size")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TotoConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        unknown = set(data) - CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unknown TotoConfig parameters: {sorted(unknown)!r}")
        return cls(**data)  # type: ignore[arg-type]


CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(TotoConfig))


def latest_valid_clamped(points: tuple[HistoryPoint, ...], as_of_utc: int) -> HistoryPoint | None:
    for pt in reversed(points):
        if pt.timestamp_utc <= as_of_utc and pt.load_kw is not None:
            return pt
    return None


def materialize_context_grid(
    points: tuple[HistoryPoint, ...],
    anchor_utc: int,
    context_steps: int,
    min_valid_points: int,
    normalize: bool,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], int] | None:
    window_min_utc = anchor_utc - (context_steps - 1) * INTERVAL_SECONDS
    in_window = [
        pt for pt in points
        if pt.load_kw is not None and window_min_utc <= pt.timestamp_utc <= anchor_utc
    ]
    if len(in_window) < min_valid_points:
        return None
    grid_start_utc = in_window[0].timestamp_utc
    n_steps = (anchor_utc - grid_start_utc) // INTERVAL_SECONDS + 1
    values = np.zeros(n_steps, dtype=np.float32)
    valid_mask = np.zeros(n_steps, dtype=np.bool_)
    for pt in in_window:
        assert pt.load_kw is not None
        idx = (pt.timestamp_utc - grid_start_utc) // INTERVAL_SECONDS
        values[idx] = np.float32(pt.load_kw / pt.active_entities if normalize else pt.load_kw)
        valid_mask[idx] = True
    return values, valid_mask, len(in_window)


def extrapolate_toto_quantile(
    native_quantiles: NDArray[np.float64], target_quantile: float, tail_df: float
) -> tuple[float, bool]:
    arr = np.asarray(native_quantiles, dtype=np.float64)
    if arr.shape != (len(NATIVE_QUANTILES),) or not bool(np.isfinite(arr).all()):
        raise ValueError(f"native_quantiles must be 9 finite floats, got shape={arr.shape}")
    q = np.sort(arr)
    if NATIVE_QUANTILES[0] <= target_quantile <= NATIVE_QUANTILES[-1]:
        return float(np.interp(target_quantile, NATIVE_QUANTILES, q)), False
    t_80 = float(special.stdtrit(tail_df, 0.8))
    t_90 = float(special.stdtrit(tail_df, 0.9))
    if target_quantile > NATIVE_QUANTILES[-1]:
        q50, q80, q90 = float(q[4]), float(q[7]), float(q[8])
        scale = max((q90 - q50) / t_90, (q80 - q50) / t_80, (q90 - q80) / (t_90 - t_80))
        t_q = float(special.stdtrit(tail_df, target_quantile))
        return q90 + scale * (t_q - t_90), True
    q10, q20, q50 = float(q[0]), float(q[1]), float(q[4])
    scale = max((q50 - q10) / t_90, (q50 - q20) / t_80, (q20 - q10) / (t_90 - t_80))
    t_q = float(special.stdtrit(tail_df, 1.0 - target_quantile))
    return q10 - scale * (t_q - t_90), True
