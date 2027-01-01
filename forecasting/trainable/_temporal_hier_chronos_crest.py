from __future__ import annotations

from dataclasses import dataclass
import math
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.baselines._tail_math import compute_smoothed_tod_sigma
from forecasting.trainable._series import SECONDS_PER_DAY, SLOTS_PER_DAY, local_seconds_grid

_Z_Q99 = 2.3263478740408408
_MAD_TO_SIGMA = 1.4826
_SCALE_EPS = 1e-6
_SPREAD_EPS = 1e-4
_WEEKEND_SHRINKAGE_DAYS = 4.0
_MAX_SVD_RANK = 3
_ALPHA_MIN = 0.0
_ALPHA_MAX = 0.4
_ALPHA_RIDGE = 8.0
_MIN_BLOCK_FILL = 0.5
_MIN_DAY_FILL = 0.5


@dataclass(frozen=True, slots=True)
class CompleteBlockSeries:

    block_starts: NDArray[np.int64]
    block_means: NDArray[np.float64]
    block_seconds: int
    valid_count: int


@dataclass(frozen=True, slots=True)
class DiurnalCrestModel:

    weekday_curve: NDArray[np.float64]
    weekend_curve: NDArray[np.float64]
    alpha: float
    block_mean_loc: float
    block_mean_scale: float
    sigma_eps_hi: NDArray[np.float64]
    n_days: int


def block_seconds_for_horizon(horizon_seconds: int) -> int:
    if horizon_seconds <= 7 * SECONDS_PER_DAY:
        return 3600
    return 6 * 3600


def target_block_start(ts_utc: int, block_seconds: int) -> int:
    return (ts_utc // block_seconds) * block_seconds


def _empty_blocks(block_seconds: int) -> CompleteBlockSeries:
    return CompleteBlockSeries(
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), block_seconds, 0
    )


def build_complete_blocks(
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    block_seconds: int,
    max_blocks: int,
) -> CompleteBlockSeries:
    bucket_steps = max(1, block_seconds // INTERVAL_SECONDS)
    if timestamps_utc.size < bucket_steps:
        return _empty_blocks(block_seconds)
    first_ts, last_ts = int(timestamps_utc[0]), int(timestamps_utc[-1])
    first_start = ((first_ts + block_seconds - 1) // block_seconds) * block_seconds
    last_start = ((last_ts - (block_seconds - INTERVAL_SECONDS)) // block_seconds) * block_seconds
    if last_start < first_start:
        return _empty_blocks(block_seconds)
    total_blocks = (last_start - first_start) // block_seconds + 1
    if total_blocks > max_blocks:
        first_start = last_start - (max_blocks - 1) * block_seconds
        total_blocks = max_blocks
    i0 = (first_start - first_ts) // INTERVAL_SECONDS
    reshaped = values[i0 : i0 + total_blocks * bucket_steps].reshape(total_blocks, bucket_steps)
    counts = np.sum(np.isfinite(reshaped), axis=1)
    min_fill = math.ceil(bucket_steps * _MIN_BLOCK_FILL)
    means = np.where(counts >= min_fill, np.nansum(reshaped, axis=1) / np.maximum(counts, 1), np.nan)
    starts = first_start + np.arange(total_blocks, dtype=np.int64) * block_seconds
    return CompleteBlockSeries(starts, means, block_seconds, int(np.sum(np.isfinite(means))))


def _cyclic_smooth(curve: NDArray[np.float64]) -> NDArray[np.float64]:
    out = curve.astype(np.float64, copy=True)
    for _ in range(2):
        out = 0.25 * np.roll(out, 1) + 0.50 * out + 0.25 * np.roll(out, -1)
    return out - float(np.mean(out))


def _extract_normal_day_rows(
    values: NDArray[np.float64], timestamps_utc: NDArray[np.int64], tz: ZoneInfo
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    if timestamps_utc.size == 0:
        return np.empty((0, SLOTS_PER_DAY), dtype=np.float64), np.empty(0, dtype=np.bool_)
    local_sec = local_seconds_grid(timestamps_utc, tz)
    local_days = local_sec // SECONDS_PER_DAY
    tod_slots = ((local_sec % SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    offsets = local_sec - timestamps_utc
    min_fill = math.ceil(SLOTS_PER_DAY * _MIN_DAY_FILL)
    rows: list[NDArray[np.float64]] = []
    wknds: list[bool] = []
    for day in np.unique(local_days):
        mask = local_days == day
        day_offs = offsets[mask]
        if day_offs.size == 0 or int(day_offs.min()) != int(day_offs.max()):
            continue
        day_vals = values[mask]
        fin = np.isfinite(day_vals)
        if int(np.sum(fin)) < min_fill:
            continue
        row = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
        mean_val = float(np.mean(day_vals[fin]))
        row[tod_slots[mask][fin]] = day_vals[fin] - mean_val
        rows.append(row)
        wknds.append(int((int(day) + 3) % 7) >= 5)
    if not rows:
        return np.empty((0, SLOTS_PER_DAY), dtype=np.float64), np.empty(0, dtype=np.bool_)
    return np.vstack(rows), np.asarray(wknds, dtype=np.bool_)


def _fit_svd_curves(
    day_matrix: NDArray[np.float64], is_wknd: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_days = day_matrix.shape[0]
    if n_days == 0:
        zeros = np.zeros(SLOTS_PER_DAY, dtype=np.float64)
        return zeros, zeros.copy()
    u, s, vt = np.linalg.svd(day_matrix, full_matrices=False)
    rank = min(_MAX_SVD_RANK, n_days, SLOTS_PER_DAY)
    recon = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    wkdy_mask = ~is_wknd
    raw_wkdy = np.mean(recon[wkdy_mask], axis=0) if np.any(wkdy_mask) else np.mean(recon, axis=0)
    wkdy_curve = _cyclic_smooth(raw_wkdy)
    n_wknd = int(np.sum(is_wknd))
    if n_wknd == 0:
        return wkdy_curve, wkdy_curve.copy()
    raw_wknd = _cyclic_smooth(np.mean(recon[is_wknd], axis=0))
    w = float(n_wknd) / (float(n_wknd) + _WEEKEND_SHRINKAGE_DAYS)
    wknd_curve = _cyclic_smooth(w * raw_wknd + (1.0 - w) * wkdy_curve)
    return wkdy_curve, wknd_curve


def lookup_diurnal_values(
    timestamps_utc: NDArray[np.int64],
    tz: ZoneInfo,
    weekday_curve: NDArray[np.float64],
    weekend_curve: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    local_sec = local_seconds_grid(timestamps_utc, tz)
    tod = ((local_sec % SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.intp)
    dow = ((local_sec // SECONDS_PER_DAY) + 3) % 7
    vals = np.where(dow >= 5, weekend_curve[tod], weekday_curve[tod])
    return vals.astype(np.float64), tod


def project_block_crest(
    block_start_utc: int,
    block_seconds: int,
    tz: ZoneInfo,
    weekday_curve: NDArray[np.float64],
    weekend_curve: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    bucket_steps = max(1, block_seconds // INTERVAL_SECONDS)
    slot_ts = block_start_utc + np.arange(bucket_steps, dtype=np.int64) * INTERVAL_SECONDS
    raw, tod = lookup_diurnal_values(slot_ts, tz, weekday_curve, weekend_curve)
    return raw - float(np.mean(raw)), tod


def _block_stats(block_means: NDArray[np.float64]) -> tuple[float, float]:
    fin = block_means[np.isfinite(block_means)]
    if fin.size == 0:
        return 0.0, 1.0
    loc = float(np.median(fin))
    mad = _MAD_TO_SIGMA * float(np.median(np.abs(fin - loc)))
    scale = max(mad, float(np.std(fin)), _SCALE_EPS)
    return loc, scale


def _collect_block_slot_arrays(
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    blocks: CompleteBlockSeries,
    tz: ZoneInfo,
    weekday_curve: NDArray[np.float64],
    weekend_curve: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    if blocks.valid_count == 0 or timestamps_utc.size == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, empty_f, np.empty(0, dtype=np.intp)
    bucket_steps = max(1, blocks.block_seconds // INTERVAL_SECONDS)
    first_ts = int(timestamps_utc[0])
    i0 = (int(blocks.block_starts[0]) - first_ts) // INTERVAL_SECONDS
    n_slots = blocks.block_starts.size * bucket_steps
    y_mat = values[i0 : i0 + n_slots].reshape(blocks.block_starts.size, bucket_steps)
    ts_mat = timestamps_utc[i0 : i0 + n_slots].reshape(blocks.block_starts.size, bucket_steps)
    raw_d, tod_flat = lookup_diurnal_values(ts_mat.ravel(), tz, weekday_curve, weekend_curve)
    d_mat = raw_d.reshape(blocks.block_starts.size, bucket_steps)
    mu_mat = d_mat - np.mean(d_mat, axis=1, keepdims=True)
    b_mat = np.broadcast_to(blocks.block_means[:, None], y_mat.shape)
    valid = np.isfinite(y_mat) & np.isfinite(b_mat)
    return (y_mat[valid] - b_mat[valid]), mu_mat[valid], b_mat[valid], tod_flat[valid.ravel()]


def _fit_crest_alpha(
    y_resid: NDArray[np.float64],
    mu_crest: NDArray[np.float64],
    block_means: NDArray[np.float64],
    loc: float,
    scale: float,
) -> float:
    if y_resid.size < 12:
        return 0.0
    z_b = (block_means - loc) / scale
    f_z = 2.0 * np.tanh(0.5 * z_b)
    x = f_z * mu_crest
    denom = float(np.dot(x, x)) + _ALPHA_RIDGE * (scale * scale)
    if denom <= _SCALE_EPS:
        return 0.0
    numer = float(np.dot(x, y_resid - mu_crest))
    return min(_ALPHA_MAX, max(_ALPHA_MIN, numer / denom))


def _fit_sigma_eps_hi(
    eps: NDArray[np.float64], tod_slots: NDArray[np.intp], n_days: int
) -> NDArray[np.float64]:
    if eps.size < 12:
        fb = max(float(np.std(eps)) if eps.size >= 2 else 0.0, _SPREAD_EPS)
        return np.full(SLOTS_PER_DAY, fb, dtype=np.float64)
    lodo_mult = float(n_days) / float(max(n_days - 1, 1)) if n_days >= 2 else 1.0
    adj = eps * lodo_mult
    prior = max(6.0, float(n_days))
    sig_sym, _ = compute_smoothed_tod_sigma(adj, tod_slots, stride_steps=6, prior_strength=prior)
    pos_mask = adj >= 0.0
    if int(np.sum(pos_mask)) < 12:
        return np.maximum(sig_sym, _SPREAD_EPS)
    mirror_err = np.concatenate((adj[pos_mask], -adj[pos_mask]))
    mirror_tod = np.concatenate((tod_slots[pos_mask], tod_slots[pos_mask]))
    sig_hi, _ = compute_smoothed_tod_sigma(mirror_err, mirror_tod, stride_steps=6, prior_strength=prior)
    return np.maximum(np.maximum(sig_sym, sig_hi), _SPREAD_EPS)


def fit_diurnal_crest_model(
    values: NDArray[np.float64],
    timestamps_utc: NDArray[np.int64],
    block_seconds: int,
    max_blocks: int,
    tz: ZoneInfo,
) -> DiurnalCrestModel:
    day_matrix, is_wknd = _extract_normal_day_rows(values, timestamps_utc, tz)
    wkdy_curve, wknd_curve = _fit_svd_curves(day_matrix, is_wknd)
    blocks = build_complete_blocks(values, timestamps_utc, block_seconds, max_blocks)
    loc, scale = _block_stats(blocks.block_means)
    y_resid, mu_crest, b_means, tod_slots = _collect_block_slot_arrays(
        values, timestamps_utc, blocks, tz, wkdy_curve, wknd_curve
    )
    alpha = _fit_crest_alpha(y_resid, mu_crest, b_means, loc, scale)
    z_b = (b_means - loc) / scale
    crest_pred = (1.0 + alpha * 2.0 * np.tanh(0.5 * z_b)) * mu_crest
    sigma_eps_hi = _fit_sigma_eps_hi(y_resid - crest_pred, tod_slots, day_matrix.shape[0])
    return DiurnalCrestModel(wkdy_curve, wknd_curve, alpha, loc, scale, sigma_eps_hi, day_matrix.shape[0])


def evaluate_slot_anchor(
    q50_block: float,
    q99_block: float,
    mu_crest_slot: float,
    sigma_eps_slot: float,
    model: DiurnalCrestModel,
) -> tuple[float, float, float]:
    sigma_b = max((q99_block - q50_block) / _Z_Q99, _SPREAD_EPS)
    z_b = (q50_block - model.block_mean_loc) / model.block_mean_scale
    crest = (1.0 + model.alpha * 2.0 * math.tanh(0.5 * z_b)) * mu_crest_slot
    sigma_tot = math.hypot(sigma_b, max(sigma_eps_slot, 0.0))
    q50_5m = q50_block + crest
    q99_5m = q50_5m + _Z_Q99 * sigma_tot
    return q50_5m, q99_5m, sigma_tot
