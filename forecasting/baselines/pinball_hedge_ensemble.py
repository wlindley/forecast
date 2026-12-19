from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
import json
import math

import numpy as np
from numpy.typing import NDArray

from forecast_common.validation import require_finite_float
from forecast_data import INTERVAL_SECONDS, validate_identifier
from forecasting.base import (
    DirectForecasterRegistration,
    Forecaster,
    ForecasterCodec,
    validate_can_predict_args,
    validate_predict_inputs,
)
from forecasting.baselines._hedge_eval import (
    CausalProfiles,
    SharedHistory,
    build_causal_profiles,
    build_shared_history,
    eval_diurnal_ratio,
    eval_generic_member,
    eval_persistence,
    eval_persistence_residual_quantile,
    eval_ramp_blended_seasonal,
    eval_seasonal_quantile,
)
from forecasting.baselines.diurnal_ratio import DiurnalRatioForecaster
from forecasting.baselines.knn_trajectory_analog import KnnTrajectoryAnalogForecaster
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import PersistenceResidualQuantileForecaster
from forecasting.baselines.ramp_blended_seasonal import RampBlendedSeasonalForecaster
from forecasting.baselines.seasonal_quantile import SeasonalQuantileForecaster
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
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.scoring import pinball_loss

PINBALL_HEDGE_ENSEMBLE_MODEL_NAME = "pinball_hedge_ensemble"
PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION = "1"
PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION = "1"

DEFAULT_MEMBERS: tuple[str, ...] = (
    "diurnal_ratio",
    "ramp_blended_seasonal",
    "persistence_residual_quantile",
    "seasonal_quantile",
)
DEFAULT_EVAL_WINDOW_SECONDS = 864_000
DEFAULT_EVAL_STRIDE_SECONDS = 3_600
DEFAULT_DECAY_HALF_LIFE_DAYS = 3.0
DEFAULT_ETA = 3.0

_SECONDS_PER_DAY = 86_400.0
_MAD_SCALE = 1.4826
_FAST_EVAL_NAMES: frozenset[str] = frozenset({
    "persistence",
    "diurnal_ratio",
    "ramp_blended_seasonal",
    "persistence_residual_quantile",
    "seasonal_quantile",
})
_BUILTIN_FACTORIES: dict[str, Callable[[], Forecaster]] = {
    "diurnal_ratio": DiurnalRatioForecaster,
    "knn_trajectory_analog": KnnTrajectoryAnalogForecaster,
    "persistence": PersistenceForecaster,
    "persistence_residual_quantile": PersistenceResidualQuantileForecaster,
    "ramp_blended_seasonal": RampBlendedSeasonalForecaster,
    "seasonal_quantile": SeasonalQuantileForecaster,
}


def _require_pos_float(value: object, name: str) -> float:
    num = require_finite_float(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be > 0, got {num!r}")
    return num


def _validate_members(raw: object) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError(f"members must be a non-empty sequence of model names, got {raw!r}")
    validated: list[str] = []
    seen: set[str] = set()
    for item in raw:
        name = validate_identifier(item, "member")
        if name == PINBALL_HEDGE_ENSEMBLE_MODEL_NAME:
            raise ValueError(f"Ensemble cannot include itself as a member: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate ensemble member: {name!r}")
        seen.add(name)
        validated.append(name)
    return tuple(validated)


@dataclass(frozen=True)
class PinballHedgeEnsembleConfig:

    members: tuple[str, ...] = DEFAULT_MEMBERS
    eval_window_seconds: int = DEFAULT_EVAL_WINDOW_SECONDS
    eval_stride_seconds: int = DEFAULT_EVAL_STRIDE_SECONDS
    decay_half_life_days: float = DEFAULT_DECAY_HALF_LIFE_DAYS
    eta: float = DEFAULT_ETA

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", _validate_members(self.members))
        win = require_aligned_span(self.eval_window_seconds, "eval_window_seconds", allow_zero=False)
        stride = require_aligned_span(self.eval_stride_seconds, "eval_stride_seconds", allow_zero=False)
        if stride > win:
            raise ValueError(f"eval_stride_seconds ({stride}) must be <= eval_window_seconds ({win})")
        object.__setattr__(self, "decay_half_life_days", _require_pos_float(self.decay_half_life_days, "decay_half_life_days"))
        object.__setattr__(self, "eta", _require_pos_float(self.eta, "eta"))

    def to_dict(self) -> dict[str, object]:
        return {
            "members": list(self.members),
            "eval_window_seconds": self.eval_window_seconds,
            "eval_stride_seconds": self.eval_stride_seconds,
            "decay_half_life_days": self.decay_half_life_days,
            "eta": self.eta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PinballHedgeEnsembleConfig:
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        keys = set(data)
        if keys != _CONFIG_KEYS:
            missing, extra = sorted(_CONFIG_KEYS - keys), sorted(keys - _CONFIG_KEYS)
            raise ValueError(f"Invalid PinballHedgeEnsembleConfig keys (missing={missing}, extra={extra})")
        return cls(**data)  # type: ignore[arg-type]


_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(PinballHedgeEnsembleConfig))


def _resolve_config(
    config: PinballHedgeEnsembleConfig | None, overrides: Mapping[str, object]
) -> PinballHedgeEnsembleConfig:
    if config is not None and not isinstance(config, PinballHedgeEnsembleConfig):
        raise TypeError(f"config must be PinballHedgeEnsembleConfig, got {type(config).__name__}")
    base = config if config is not None else PinballHedgeEnsembleConfig()
    if not overrides:
        return base
    unknown = set(overrides) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown PinballHedgeEnsembleConfig parameters: {sorted(unknown)!r}")
    merged = base.to_dict()
    merged.update(overrides)
    return PinballHedgeEnsembleConfig.from_dict(merged)


def _resolve_members(
    config: PinballHedgeEnsembleConfig,
    member_forecasters: Sequence[Forecaster] | None,
    registry: ForecasterRegistry | None,
) -> tuple[tuple[Forecaster, ...], frozenset[str]]:
    if member_forecasters is not None:
        return _validate_injected_members(config, member_forecasters), frozenset()
    if registry is not None:
        if not isinstance(registry, ForecasterRegistry):
            raise TypeError(f"registry must be ForecasterRegistry, got {type(registry).__name__}")
        return tuple(registry.create(name) for name in config.members), frozenset()
    resolved: list[Forecaster] = []
    fast_names: set[str] = set()
    ext_reg: ForecasterRegistry | None = None
    for name in config.members:
        factory = _BUILTIN_FACTORIES.get(name)
        if factory is not None:
            resolved.append(factory())
            if name in _FAST_EVAL_NAMES:
                fast_names.add(name)
        else:
            if ext_reg is None:
                ext_reg = default_registry()
            resolved.append(ext_reg.create(name))
    return tuple(resolved), frozenset(fast_names)


def _validate_injected_members(
    config: PinballHedgeEnsembleConfig, member_forecasters: Sequence[Forecaster]
) -> tuple[Forecaster, ...]:
    if isinstance(member_forecasters, (str, bytes)) or not member_forecasters:
        raise ValueError("member_forecasters must be a non-empty sequence of Forecaster")
    out: list[Forecaster] = []
    for item in member_forecasters:
        if not isinstance(item, Forecaster):
            raise TypeError(f"member_forecasters elements must be Forecaster, got {type(item).__name__}")
        out.append(item)
    names = tuple(m.spec.name for m in out)
    if names != config.members:
        raise ValueError(f"member_forecasters names {names!r} must match config.members {config.members!r}")
    return tuple(out)


def _merge_history_specs(members: tuple[Forecaster, ...], eval_window_seconds: int) -> HistorySpec:
    lookback = max(m.spec.history.lookback_seconds for m in members) + eval_window_seconds
    covariates = tuple(dict.fromkeys(c for m in members for c in m.spec.history.covariates))
    include_children = any(m.spec.history.include_children for m in members)
    child_lb: int | None = None
    if include_children:
        raw_child = max(m.spec.history.effective_children_lookback_seconds for m in members) + eval_window_seconds
        child_lb = min(lookback, raw_child)
    return HistorySpec(
        lookback_seconds=lookback,
        covariates=covariates,
        include_children=include_children,
        children_lookback_seconds=child_lb,
    )


def _select_eval_origins(
    hist: SharedHistory, config: PinballHedgeEnsembleConfig, horizon_seconds: int
) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.float64]]:
    h_steps = horizon_seconds // INTERVAL_SECONDS
    s_max = (hist.dense_load.size - 1) - h_steps
    if s_max < 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    stride = config.eval_stride_seconds // INTERVAL_SECONDS
    win_steps = config.eval_window_seconds // INTERVAL_SECONDS
    s_min = max(0, (hist.dense_load.size - 1) - win_steps)
    if s_max < s_min:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    count = (s_max - s_min) // stride + 1
    idx = (s_max - np.arange(count - 1, -1, -1, dtype=np.int32) * stride)
    actuals = hist.dense_load[idx + h_steps]
    ok = np.isfinite(actuals)
    idx, actuals = idx[ok], actuals[ok]
    origins = hist.ts_start + idx.astype(np.int64) * INTERVAL_SECONDS
    return idx, origins, actuals


def _vectorized_pinball(
    preds: NDArray[np.float64], actuals: NDArray[np.float64], quantile: float
) -> NDArray[np.float64]:
    if preds.size == 1 and np.isfinite(preds.item()):
        return np.array(pinball_loss(float(preds.item()), float(actuals.item()), quantile=quantile), dtype=np.float64)
    diff = actuals - preds
    return np.where(diff > 0.0, quantile * diff, np.where(diff < 0.0, (1.0 - quantile) * (-diff), 0.0))


def _score_active_members(
    eval_preds: NDArray[np.float64],
    actuals: NDArray[np.float64],
    pers_preds: NDArray[np.float64],
    eval_origins: NDArray[np.int64],
    as_of_utc: int,
    horizon_seconds: int,
    quantile: float,
    decay_half_life_days: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_active, n_eval = eval_preds.shape
    if n_eval == 0:
        return np.full(n_active, np.nan, dtype=np.float64), np.empty((n_active, 0), dtype=np.float64)
    dt_days = (as_of_utc - (eval_origins + horizon_seconds)).astype(np.float64) / _SECONDS_PER_DAY
    w_time = np.power(2.0, -dt_days / decay_half_life_days)
    pers_loss = np.where(np.isfinite(pers_preds), _vectorized_pinball(pers_preds, actuals, quantile), np.nan)
    raw_loss = np.where(np.isfinite(eval_preds), _vectorized_pinball(eval_preds, actuals[None, :], quantile), np.nan)
    slot_losses = np.where(np.isfinite(raw_loss), raw_loss, pers_loss[None, :])
    valid = np.isfinite(slot_losses)
    w_sum = np.sum(np.where(valid, w_time[None, :], 0.0), axis=1)
    l_sum = np.sum(np.where(valid, slot_losses * w_time[None, :], 0.0), axis=1)
    mean_losses = np.where(w_sum > 0.0, l_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)
    return mean_losses, slot_losses


def _compute_hedge_weights(
    mean_losses: NDArray[np.float64], slot_losses: NDArray[np.float64], eta: float
) -> tuple[NDArray[np.float64], float]:
    n = mean_losses.size
    if n == 1:
        return np.ones(1, dtype=np.float64), 0.0
    finite = np.isfinite(mean_losses)
    if not bool(finite.any()):
        return np.full(n, 1.0 / n, dtype=np.float64), 0.0
    losses = np.where(finite, mean_losses, float(np.max(mean_losses[finite])))
    min_l = float(np.min(losses))
    spread = float(np.max(losses)) - min_l
    if spread <= 0.0:
        return np.full(n, 1.0 / n, dtype=np.float64), 0.0
    med_l = float(np.median(losses))
    valid_slots = slot_losses[np.isfinite(slot_losses)]
    mad_l = _MAD_SCALE * float(np.median(np.abs(valid_slots - float(np.median(valid_slots))))) if valid_slots.size else 0.0
    scale = max(med_l, mad_l)
    if scale <= 0.0:
        scale = spread
    logits = -eta * (losses - min_l) / scale
    exp_w = np.exp(np.maximum(logits, -700.0))
    return exp_w / float(np.sum(exp_w)), scale


def _eval_fast_member(
    name: str,
    hist: SharedHistory,
    profiles: CausalProfiles | None,
    eval_idx: NDArray[np.int32],
    request: ForecastRequest,
) -> tuple[NDArray[np.float64], float | None]:
    if name == "persistence":
        return eval_persistence(hist, eval_idx, request.origin_utc)
    if name == "diurnal_ratio":
        assert profiles is not None
        return eval_diurnal_ratio(hist, profiles, eval_idx, request)
    if name == "ramp_blended_seasonal":
        assert profiles is not None
        return eval_ramp_blended_seasonal(hist, profiles, eval_idx, request)
    if name == "persistence_residual_quantile":
        return eval_persistence_residual_quantile(hist, eval_idx, request)
    return eval_seasonal_quantile(hist, eval_idx, request)


def _build_metadata(
    member_names: tuple[str, ...],
    active_idx: list[int],
    weights: NDArray[np.float64],
    mean_losses: NDArray[np.float64],
    n_eval: int,
    loss_scale: float,
) -> tuple[tuple[str, str], ...]:
    weight_map = {member_names[active_idx[i]]: float(weights[i]) for i in range(len(active_idx))}
    loss_map = {member_names[active_idx[i]]: float(mean_losses[i]) for i in range(len(active_idx))}
    items: list[tuple[str, str]] = [
        ("active_members", ",".join(member_names[i] for i in active_idx)),
        ("eval_origins", str(n_eval)),
        ("loss_scale_kw", f"{loss_scale:.6f}"),
    ]
    for name in member_names:
        items.append((f"weight_{name}", f"{weight_map.get(name, 0.0):.6f}"))
    for name in member_names:
        loss_val = loss_map.get(name)
        if loss_val is None:
            items.append((f"loss_{name}", "abstained"))
        elif math.isfinite(loss_val):
            items.append((f"loss_{name}", f"{loss_val:.6f}"))
        else:
            items.append((f"loss_{name}", "none"))
    return tuple(items)


class PinballHedgeEnsembleForecaster(Forecaster):

    def __init__(
        self,
        config: PinballHedgeEnsembleConfig | None = None,
        *,
        member_forecasters: Sequence[Forecaster] | None = None,
        registry: ForecasterRegistry | None = None,
        **overrides: object,
    ) -> None:
        self._config = _resolve_config(config, overrides)
        self._members, self._fast_names = _resolve_members(self._config, member_forecasters, registry)
        self._needs_profiles = bool(self._fast_names & {"diurnal_ratio", "ramp_blended_seasonal"})
        member_tier = (
            ComputeTier.HEAVY
            if any(m.spec.compute_tier is ComputeTier.HEAVY for m in self._members)
            else ComputeTier.FAST
        )
        self._spec = ForecasterSpec(
            name=PINBALL_HEDGE_ENSEMBLE_MODEL_NAME,
            version=PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION,
            history=_merge_history_specs(self._members, self._config.eval_window_seconds),
            description="Online pinball-loss-weighted Hedge ensemble over diverse direct forecasters.",
            compute_tier=member_tier,
        )

    @property
    def spec(self) -> ForecasterSpec:
        return self._spec

    @property
    def config(self) -> PinballHedgeEnsembleConfig:
        return self._config

    @property
    def members(self) -> tuple[Forecaster, ...]:
        return self._members

    def can_predict(
        self, horizon_seconds: int, *, available_history_seconds: int | None = None
    ) -> tuple[bool, str | None]:
        horizon, available = validate_can_predict_args(
            horizon_seconds, available_history_seconds=available_history_seconds
        )
        if horizon >= self._config.eval_window_seconds:
            return (
                False,
                f"horizon ({horizon}s) must be < eval_window_seconds ({self._config.eval_window_seconds}s)",
            )
        if available is not None and available <= horizon:
            return (False, f"available_history_seconds ({available}s) must exceed horizon ({horizon}s)")
        for member in self._members:
            ok, _ = member.can_predict(horizon, available_history_seconds=available)
            if ok:
                return (True, None)
        return (False, f"no ensemble member supports horizon {horizon}s")

    def _evaluate_all_members(
        self,
        context: ForecastContext,
        request: ForecastRequest,
        hist: SharedHistory | None,
        eval_idx: NDArray[np.int32],
        eval_origins: NDArray[np.int64],
    ) -> tuple[list[NDArray[np.float64]], list[float | None]]:
        profiles: CausalProfiles | None = None
        if self._needs_profiles and hist is not None:
            profiles = build_causal_profiles(hist)
        eval_list: list[NDArray[np.float64]] = []
        cur_list: list[float | None] = []
        for member in self._members:
            name = member.spec.name
            if hist is not None and name in self._fast_names:
                ep, cp = _eval_fast_member(name, hist, profiles, eval_idx, request)
            else:
                ep, cp = eval_generic_member(member, context, eval_origins, request)
            eval_list.append(ep)
            cur_list.append(cp)
        return eval_list, cur_list

    def predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None:
        validate_predict_inputs(context, request)
        hist = build_shared_history(context)
        if hist is not None:
            eval_idx, eval_origins, actuals = _select_eval_origins(hist, self._config, request.horizon_seconds)
            pers_preds, _ = eval_persistence(hist, eval_idx, request.origin_utc)
        else:
            eval_idx = np.empty(0, dtype=np.int32)
            eval_origins = np.empty(0, dtype=np.int64)
            actuals = np.empty(0, dtype=np.float64)
            pers_preds = np.empty(0, dtype=np.float64)
        eval_list, cur_list = self._evaluate_all_members(context, request, hist, eval_idx, eval_origins)
        active_idx = [i for i, pred in enumerate(cur_list) if pred is not None and math.isfinite(pred)]
        if not active_idx:
            return None
        active_eval = np.vstack([eval_list[i] for i in active_idx]) if eval_origins.size else np.empty((len(active_idx), 0), dtype=np.float64)
        active_cur = np.array([float(cur_list[i]) for i in active_idx], dtype=np.float64)  # type: ignore[arg-type]
        mean_losses, slot_losses = _score_active_members(
            active_eval, actuals, pers_preds, eval_origins, context.as_of_utc,
            request.horizon_seconds, request.target_quantile, self._config.decay_half_life_days,
        )
        weights, scale = _compute_hedge_weights(mean_losses, slot_losses, self._config.eta)
        predicted_kw = float(np.sum(weights * active_cur))
        meta = _build_metadata(self._config.members, active_idx, weights, mean_losses, int(eval_origins.size), scale)
        return Forecast(
            context.series, request.origin_utc, request.horizon_seconds, request.target_quantile,
            predicted_kw, self._spec.name, self._spec.version, metadata=meta,
        )


class PinballHedgeEnsembleCodec(ForecasterCodec):

    @property
    def model_name(self) -> str:
        return PINBALL_HEDGE_ENSEMBLE_MODEL_NAME

    @property
    def model_version(self) -> str:
        return PINBALL_HEDGE_ENSEMBLE_MODEL_VERSION

    @property
    def format_version(self) -> str:
        return PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION

    def serialize(self, forecaster: Forecaster) -> bytes:
        if not isinstance(forecaster, PinballHedgeEnsembleForecaster):
            raise TypeError(f"Expected PinballHedgeEnsembleForecaster, got {type(forecaster).__name__}")
        payload = {"format_version": PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION, "config": forecaster.config.to_dict()}
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def deserialize(self, payload: bytes, manifest: ArtifactManifest) -> PinballHedgeEnsembleForecaster:
        if manifest.format_version != PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format_version: {manifest.format_version!r}")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or data.get("format_version") != PINBALL_HEDGE_ENSEMBLE_FORMAT_VERSION:
            raise ValueError(f"Invalid PinballHedgeEnsembleForecaster payload: {data!r}")
        raw_cfg = data.get("config")
        if not isinstance(raw_cfg, dict) or set(raw_cfg) != _CONFIG_KEYS:
            raise ValueError(f"Invalid PinballHedgeEnsembleConfig payload keys: {raw_cfg!r}")
        return PinballHedgeEnsembleForecaster(PinballHedgeEnsembleConfig.from_dict(raw_cfg))


def _build_pinball_hedge_ensemble(params: Mapping[str, object]) -> Forecaster:
    if not params:
        return PinballHedgeEnsembleForecaster()
    return PinballHedgeEnsembleForecaster(_resolve_config(None, params))


REGISTRATION = DirectForecasterRegistration(
    spec=PinballHedgeEnsembleForecaster().spec,
    factory=_build_pinball_hedge_ensemble,
    codecs=(PinballHedgeEnsembleCodec(),),
)
