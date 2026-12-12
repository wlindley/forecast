# Issue #108: `KnnTrajectoryAnalogForecaster` (Zero-Fit CPU)

Status: **proposed** (awaiting owner approval)

## 1. Goal & Scope

Implement `KnnTrajectoryAnalogForecaster` — a non-parametric, training-free (`ModelKind.DIRECT`) `Forecaster` that matches the pre-origin 2–4h load trajectory (levels + first-differences) against historical trajectories at the same local time-of-day (and optional weekday/weekend day type), weights the `K` nearest analogs with an RBF kernel, and emits calibrated quantile forecasts (including heavy-tailed upper-tail extrapolation for `q = 0.999`).

### Key Properties
- **Zero offline fitting (`ModelKind.DIRECT`)**: stateless `predict()` with versioned UTF-8 JSON `KnnTrajectoryAnalogCodec` (never `pickle`), registered as `"knn_trajectory_analog"` in `forecasting.registry.default_registry()`.
- **Zero new dependencies**: uses stdlib (`dataclasses`, `datetime`, `json`, `math`, `zoneinfo`), `numpy`, and `scipy.stats` (already in `requirements.txt`).
- **Strict zero lookahead**: enforces `validate_predict_inputs(context, request)` and requires `s + effective_horizon <= context.as_of_utc` for every candidate origin `s`.
- **Fast CPU execution (`<= 10 ms/call`)**: avoids per-tick `ZoneInfo` calls by resolving candidate local-TOD timestamps per calendar day (~61 days) and computing all trajectory distances in vectorized `numpy`.

---

## 2. Module Layout & Strict One-Way DAG

No changes to `quality/contract/layers.json` or `quality/contract/allowlist.json`.

```mermaid
flowchart TD
  FC["forecast_common.validation"] --> MOD["forecasting.models"]
  FD["forecast_data (public facade)"] --> MOD
  FD --> BASE["forecasting.base"]
  MOD --> BASE
  NP["numpy + scipy.stats"] --> KNN["forecasting.baselines.knn_trajectory_analog"]
  FC --> KNN
  FD --> KNN
  MOD --> KNN
  BASE --> KNN
  BASE --> PER["forecasting.baselines.persistence"]
  KNN --> BINIT["forecasting.baselines.__init__"]
  PER --> BINIT
  BINIT --> REG["forecasting.registry (default_registry)"]
  REG --> FINIT["forecasting.__init__"]
```

### Files to Add / Update
1. **Add** `forecasting/baselines/knn_trajectory_analog.py` — `KnnTrajectoryAnalogConfig`, `KnnTrajectoryAnalogForecaster`, `KnnTrajectoryAnalogCodec`, and focused private helpers (every function `< 30` SLOC, zero nested functions, `User docs:` & `Maintainer docs:` module docstring, strict `mypy`).
2. **Update** `forecasting/baselines/__init__.py` — re-export `KnnTrajectoryAnalogConfig`, `KnnTrajectoryAnalogForecaster`, `KnnTrajectoryAnalogCodec`.
3. **Update** `forecasting/registry.py` — register `"knn_trajectory_analog"` and `KnnTrajectoryAnalogCodec()` in `default_registry()` with strict parameter validation.
4. **Update** `forecasting/__init__.py` — re-export the new classes in `__all__`.
5. **Update** `forecasting/README.md` — add `knn_trajectory_analog` to module DAG and docs.
6. **Add** `forecasting/tests/test_knn_trajectory_analog.py` — boundary tests (no `unittest.mock`).
7. **Update** `forecasting/tests/test_registry.py` & `backtesting/tests/test_cli.py` — update assertions expecting exact `default_registry()` direct-forecaster / codec lists.

---

## 3. Public Interfaces & Configuration Contract

### Constants
- `KNN_ANALOG_MODEL_NAME = "knn_trajectory_analog"`
- `KNN_ANALOG_MODEL_VERSION = "1"`
- `KNN_ANALOG_FORMAT_VERSION = "1"`

### `KnnTrajectoryAnalogConfig` (`@dataclass(frozen=True)`)
Immutable, self-validating configuration with `to_dict()` and `from_dict(mapping)` (strict unknown-key rejection, shared by both `default_registry()` factory and `KnnTrajectoryAnalogCodec`):

| Field | Type | Default | Validation / Invariant |
|---|---|---|---|
| `lookback_seconds` | `int` | `5_184_000` (60d) | 5m-aligned, `> window_seconds` |
| `window_seconds` | `int` | `10_800` (3h = 36 steps) | 5m-aligned, `>= 600` (>= 2 steps so first-differences exist) |
| `tod_window_seconds` | `int` | `1_800` (±30m = ±6 steps) | 5m-aligned, `0 <= tod_window_seconds <= 43_200` |
| `k_neighbors` | `int` | `50` | positive `int`, `>= min_neighbors` |
| `min_neighbors` | `int` | `10` | `int >= 3` |
| `match_day_type` | `bool` | `True` | `isinstance(..., bool)`; weekday (Mon–Fri) vs weekend (Sat–Sun) with automatic fallback |
| `normalize_by_active_entities` | `bool` | `True` | `isinstance(..., bool)`; divide `load_kw` by `active_entities`, rescale output at origin |
| `distance_metric` | `Literal["l2", "l1"]` | `"l2"` | must be `"l2"` or `"l1"` |
| `diff_weight` | `float` | `1.0` | finite `>= 0.0` (relative weight on first-difference distance vs level distance) |
| `max_staleness_seconds` | `int` | `3_600` (1h) | 5m-aligned, `>= 0` |
| `min_valid_fraction` | `float` | `0.75` | finite in `(0.0, 1.0]` |
| `max_interp_gap_steps` | `int` | `2` (10m) | non-negative `int`; max interior missing run linearly interpolated for feature matching |
| `tail_threshold_quantile` | `float` | `0.95` | finite in `(0.5, 0.99]` |
| `tail_df` | `float` | `4.5` | finite `> 2.0` (middle of `4..5`; finite variance, heavy upper tail) |

### `KnnTrajectoryAnalogForecaster(Forecaster)`
- `__init__(self, config: KnnTrajectoryAnalogConfig | None = None) -> None`
- `spec -> ForecasterSpec`:
  - `name = "knn_trajectory_analog"`, `version = "1"`
  - `history = HistorySpec(lookback_seconds=config.lookback_seconds + config.window_seconds + INTERVAL_SECONDS)`
    - Adding `window_seconds + INTERVAL_SECONDS` ensures even the oldest candidate origin at `origin_utc - lookback_seconds` has a complete pre-origin trajectory window and `origin_utc` itself is fetched. Shorter contexts are still handled gracefully without error (abstaining only if usable analogs `< min_neighbors`).
- `config -> KnnTrajectoryAnalogConfig`
- `predict(self, context: ForecastContext, request: ForecastRequest) -> Forecast | None`

### `KnnTrajectoryAnalogCodec(ForecasterCodec)`
- `model_name = "knn_trajectory_analog"`, `model_version = "1"`, `format_version = "1"`
- `serialize(forecaster)` -> UTF-8 JSON `{"format_version": "1", "config": forecaster.config.to_dict()}` (`sort_keys=True`).
- `deserialize(payload, manifest)` -> validates `manifest.format_version == "1"`, payload JSON object, `format_version == "1"`, and parses `KnnTrajectoryAnalogConfig.from_dict(data["config"])`. Never uses `pickle`.

---

## 4. Algorithm Details

### Step 1: Validation, Staleness & Scaling
1. Call `validate_predict_inputs(context, request)` (rejects wrong types and `context.as_of_utc > request.origin_utc`).
2. Locate `latest = context.target.latest_valid`. Abstain (`None`) if missing or `staleness = request.origin_utc - latest.timestamp_utc > config.max_staleness_seconds`.
3. Anchor at `anchor_utc = latest.timestamp_utc` with `effective_horizon = request.horizon_seconds + staleness` so `anchor_utc + effective_horizon == request.target_utc` even when the origin slot itself was missed within `max_staleness_seconds`.
4. Compute `anchor_scale = float(latest.active_entities)` if `config.normalize_by_active_entities` else `1.0` (`HistoryPoint` invariants guarantee `active_entities > 0` whenever `load_kw is not None`). Normalized anchor level is `y_anchor = latest.load_kw / anchor_scale`.

### Step 2: Dense Grid, Short-Gap Interpolation & Query Extraction
1. Slice `context.target.points` from `min_utc = max(context.target.start_utc, anchor_utc - config.lookback_seconds - config.window_seconds)` through `context.as_of_utc` into a 1D `float64` array `raw_values` (missing ticks as `NaN`), dividing each valid point by `pt.active_entities` when `normalize_by_active_entities=True`.
2. Produce `interp_values` by linearly interpolating interior `NaN` runs of length `<= config.max_interp_gap_steps` (vectorized in `numpy`). Never extrapolates past boundaries.
   - **Zero-leakage guarantee**: `raw_values` only contains observations `<= context.as_of_utc`, and every candidate origin `s` is required to have a real observed `raw_values[idx_s]` and `raw_values[idx_s + horizon_steps]`. Thus interior interpolation within `v_s` never crosses `s`, and target deltas `delta_k = raw_values[idx_s + horizon_steps] - raw_values[idx_s]` always use uninterpolated realized observations.
3. Extract `v_t` (length `W = window_seconds // 300`, ending at `anchor_idx`, left-padded with `NaN` if history is shorter than `window_seconds`). Abstain if `np.isfinite(v_t).mean() < config.min_valid_fraction`. Compute `dv_t = np.diff(v_t)`.

### Step 3: DST-Exact Sub-Millisecond Candidate Discovery
To stay well within `<= 10 ms/call` without calling `datetime.fromtimestamp` 17,280 times:
1. Convert `anchor_utc` to local time in `tz = ZoneInfo(context.timezone)` to obtain `target_tod` (seconds since local midnight) and `target_is_weekend = local_dt.weekday() >= 5`.
2. Iterate calendar dates `d` spanning `[min_candidate_date - 1d, max_candidate_date + 1d]` (~63 dates total):
   - **Fast path (non-DST day)**: when `utcoffset` at `00:00` of `d` equals `utcoffset` at `00:00` of `d + 1`, compute `midnight_utc` once and generate the `2 * (tod_window_seconds // 300) + 1` candidate UTC timestamps via integer addition (handling midnight wrap-around via circular TOD slots on `d`).
   - **DST-transition day**: for each matching wall-clock `(hh, mm)` on date `d`, test `fold=0` and `fold=1`, keep only timestamps that round-trip back to `(d, hh, mm)` in `tz` (cleanly skipping nonexistent spring-forward wall times and including both repeated fall-back wall times), deduplicated by UTC timestamp.
   - Determine `same_day_type = (d.weekday() >= 5) == target_is_weekend` on each candidate's actual local date `d`.
3. Filter candidates to strict zero-lookahead bounds `min_s <= s <= context.as_of_utc - effective_horizon` where both `raw_values[idx_s]` and `raw_values[idx_s + horizon_steps]` are finite.

### Step 4: Scale-Balanced Masked Vectorized Distance & RBF Weights
1. Gather candidate matrix `V_cand` of shape `(M, W)` via vectorized `numpy` fancy indexing (out-of-bounds negative indices masked to `NaN`) and `dV_cand = np.diff(V_cand, axis=1)`.
2. Compute mutual validity mask `lvl_mask = np.isfinite(V_cand) & np.isfinite(v_t[None, :])`; require `lvl_mask.mean(axis=1) >= config.min_valid_fraction`.
3. Normalize level and first-difference residuals by candidate-pool scales (`scale_lvl`, `scale_diff`, computed over finite entries with fallback to residual spread / `1.0` on degenerate constant series) so level and trajectory slope contribute commensurately across both `heatpump` (~500 kW) and `nz_emi` (~5,000,000 kW):
   - `"l2"`: `d_lvl = sqrt(mean_masked((V_cand - v_t)^2)) / scale_lvl`, `d_diff = sqrt(mean_masked((dV_cand - dv_t)^2)) / scale_diff`, `d = sqrt(d_lvl^2 + diff_weight * d_diff^2)`.
   - `"l1"`: `d_lvl = mean_masked(|V_cand - v_t|) / scale_lvl`, `d_diff = mean_masked(|dV_cand - dv_t|) / scale_diff`, `d = d_lvl + diff_weight * d_diff`.
4. **Day-type selection & fallback**:
   - If `config.match_day_type` and at least `config.min_neighbors` usable candidates match `target_is_weekend`, restrict selection to that subset (`day_type_fallback = False`).
   - Otherwise use all usable candidates (`day_type_fallback = True` if `match_day_type=True`).
   - If total usable candidates `< config.min_neighbors`, abstain (`None`).
5. Select top `K = min(config.k_neighbors, M_usable)` neighbors via `np.argpartition` with deterministic tie-breaking by `(distance, -timestamp_utc)` (preferring more recent analogs on exact distance ties).
6. Compute RBF weights `w_k ∝ exp(-d_k^2 / (2 * tau^2))` with `tau = median(d_k)`:
   - If `tau <= 1e-12` (at least half the selected neighbors are exact trajectory matches with `d_k == 0`), assign uniform weight across exact matches (`d_k <= 1e-12`), matching the exact `tau -> 0+` limit without division by zero.

### Step 5: Quantile Output & Heavy-Tailed Upper-Tail Extrapolation
Let `delta_k = raw_values[idx_k + horizon_steps] - raw_values[idx_k]` with normalized RBF weights `w_k`.
1. **Weighted empirical quantile `Q_emp(q)`**: sort `(delta_k, w_k)` by `delta_k` and linearly interpolate on midpoint cumulative weights `cdf_i = cumsum(w_i) - 0.5 * w_i` (symmetric, continuous, boundary-clamped).
2. **Central quantiles (`1 - q0 <= q <= q0`, default `q0 = 0.95`)**: return `delta_q = Q_emp(q)`.
3. **Extreme upper tail (`q > q0`, e.g., canonical `q = 0.999`)**:
   - Compute robust weighted Student-t scale for `df = config.tail_df` (`4.5`):
     - `s_upper = max(0.0, Q_emp(q0) - Q_emp(0.5)) / t.ppf(q0, df)` (captures right-skewed load ramps)
     - `s_std = sqrt(sum(w_k * (delta_k - w_mean)^2) * (df - 2.0) / df)` (captures extreme neighbor outliers above `q0`)
     - `s_iqr = max(0.0, Q_emp(0.75) - Q_emp(0.25)) / (t.ppf(0.75, df) - t.ppf(0.25, df))` (robust dispersion floor)
     - `scale = max(s_upper, s_std, s_iqr)`
   - Anchor continuously at `Q_emp(q0)`:
     `delta_q = max(Q_emp(q), Q_emp(q0) + scale * (t.ppf(q, df) - t.ppf(q0, df)))`
   - Why anchored weighted Student-t over PWM-GPD? With `K = 50` neighbors, only ~2–5 neighbors exceed `q0 = 0.95` (or ~5 exceed `0.90`), making 2-parameter GPD shape estimation high-variance and prone to catastrophic under-coverage or explosive tails. Anchored weighted Student-t with fixed `df = 4.5` is deterministic, continuous and monotonic across `q0`, collapses cleanly to `delta_q = Q_emp(q)` on zero-variance series, and provides calibrated heavy-tailed margin for `q = 0.999`.
   - Symmetric lower-tail extrapolation is applied identically when `q < 1 - q0` (anchoring at `Q_emp(1 - q0)` with `s_lower`).
4. **Output & Metadata**:
   - `predicted_kw = (y_anchor + delta_q) * anchor_scale`
   - Metadata keys: `source_timestamp_utc`, `staleness_seconds`, `neighbors_used`, `effective_neighbors`, `day_type_fallback`, `tail_extrapolated`, `anchor_active_entities`.

---

## 5. Boundary Test Plan & Verification

### Unit Tests (`forecasting/tests/test_knn_trajectory_analog.py`)
1. **Exact-analog retrieval**: two distinct multi-day trajectory regimes at the same local TOD (flat vs. steep ramp) -> retrieves matching regime and predicts exact `h`-step change at `q = 0.5`.
2. **Weekday/weekend matching & fallback**: matches weekday regime when `>= min_neighbors` exist; falls back to all day types (`day_type_fallback == "1"`) when same-day-type analogs `< min_neighbors`.
3. **DST transitions**: spring-forward (23h day, skipped wall-clock hour) and fall-back (25h day, repeated wall-clock hour) in `Pacific/Auckland` and `America/Los_Angeles` align by local wall-clock time-of-day without crashing or matching nonexistent slots.
4. **`active_entities` scaling**: 2× fleet growth between historical analogs and origin rescales predictions accurately when `normalize_by_active_entities=True`, vs raw-kW behavior when `False`.
5. **Missing-tick tolerance & abstention**:
   - 1–2 missing ticks inside `v_t` and `v_s` tolerated via short-gap interpolation & masked overlap.
   - Missing origin tick within `max_staleness_seconds` anchors at `latest_valid` with shifted effective horizon.
   - Abstains (`None`) on empty history, staleness `> max_staleness_seconds`, sparse `v_t` (`< min_valid_fraction`), or `< min_neighbors` usable analogs.
6. **Heavy-tail `q = 0.999` vs `q = 0.5`**: monotonic `Q(0.5) <= Q(0.95) < Q(0.999)`, `Q(0.999)` exceeds empirical max for `K = 50`, achieves `>= 99.9%` coverage on synthetic Student-t / Gaussian series, and returns exact zero delta on constant series.
7. **Zero lookahead**: `as_of_utc > origin_utc` raises `ValueError`; candidates with `s + h > as_of_utc` are strictly excluded.
8. **Distance metric (`l1` vs `l2`) & strict config validation**: rejects booleans, NaN/Inf, unaligned spans, invalid `k_neighbors < min_neighbors`, `tail_df <= 2`, unknown keys.
9. **Codec & Registry round-trip**: `KnnTrajectoryAnalogCodec` round-trips default & custom configs via `InMemoryForecasterStore` and `LocalForecasterStore` with identical predictions; `default_registry().create("knn_trajectory_analog", ...)` works and rejects unknown keys.
10. **Performance & determinism check**: 60-day (`17,280`-point) `ForecastContext` `predict()` runs within CPU budget and is bit-deterministic.

### Verification & Backtests
- `python3 tools/run_tests.py forecasting/tests backtesting/tests` (includes `mypy`)
- `python3 -m quality check` (zero new violations; all functions `< 30` SLOC; docstrings & DAG verified)
- `python3 -m backtesting list` confirms `knn_trajectory_analog` under direct forecasters
- Synthetic 90-day multi-regime walk-forward (`verify`) and `monte_carlo` backtests comparing `knn_trajectory_analog` vs `persistence` posted in the PR (note: the `forecast-agent` host intentionally lacks filesystem access to `/var/lib/forecast-data` per `docs/design/issue-67.md`, so live-data backtests run via `gh workflow run backtest.yml` on the `forecast-backtest` runner after merge, or locally where `/var/lib/forecast-data` is accessible).
