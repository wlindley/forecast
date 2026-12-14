from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime
import math
from operator import attrgetter
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from forecast_data import INTERVAL_SECONDS
from forecasting.base import Forecaster
from forecasting.baselines.diurnal_ratio import _build_causal_profiles, _row_median_and_count
from forecasting.baselines.ramp_blended_seasonal import _local_slots_grid, _theil_sen_slopes
from forecasting.models import (
    CovariatePoint,
    ForecastContext,
    ForecastRequest,
    SeriesHistory,
)

_SECONDS_PER_DAY = 86_400
_SLOTS_PER_DAY = _SECONDS_PER_DAY // INTERVAL_SECONDS
_MAD_MEAN_TO_SIGMA = 1.2533141373155001
_GET_TS = attrgetter("timestamp_utc")
_GET_ENT = attrgetter("active_entities")
_PERSISTENCE_MAX_STALENESS = 3600
_DIURNAL_MIN_RATIO = 0.25
_DIURNAL_MAX_RATIO = 4.0
_DIURNAL_RATIO_STEPS = 3600 // INTERVAL_SECONDS
_DIURNAL_DAMP_HL = 10_800.0
_DIURNAL_CAL_WINDOW = 28 * _SECONDS_PER_DAY
_DIURNAL_CAL_STRIDE = 3600
_DIURNAL_WEIGHT_HL = 14.0 * _SECONDS_PER_DAY
_DIURNAL_MIN_CAL = 24
_RAMP_SLOPE_STEPS = 1800 // INTERVAL_SECONDS
_RAMP_PHI = 0.85
_RAMP_TAU_RAMP = 2400.0
_RAMP_TAU_LEVEL = 10_800.0
_RAMP_STRIDE = 3600
_RAMP_LOOKBACK = 35 * _SECONDS_PER_DAY
_RAMP_WEIGHT_HL = 14.0 * _SECONDS_PER_DAY
_PRQ_LOOKBACK = 35 * _SECONDS_PER_DAY
_PRQ_HALF_SLOTS = 1800 // INTERVAL_SECONDS
_PRQ_MIN_SAMPLES = 5
_SQ_LOOKBACK = 42 * _SECONDS_PER_DAY
_SQ_SLOT_WINDOW = 1
_SQ_HALF_LIFE_SEC = 14.0 * _SECONDS_PER_DAY
_SQ_MIN_SAMPLES = 10


def _build_theil_sen_cache() -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    pair_i, pair_j = np.triu_indices(_RAMP_SLOPE_STEPS + 1, k=1)
    pi, pj = pair_i.astype(np.intp), pair_j.astype(np.intp)
    inv_dt = 1.0 / (pj - pi).astype(np.float64)
    diff_mat = np.zeros((_RAMP_SLOPE_STEPS + 1, pi.size), dtype=np.float64)
    cols = np.arange(pi.size, dtype=np.intp)
    diff_mat[pj, cols] = inv_dt
    diff_mat[pi, cols] = -inv_dt
    return diff_mat, pi, pj, inv_dt


_TS_DIFF_MAT, _TS_PAIR_I, _TS_PAIR_J, _TS_INV_DT = _build_theil_sen_cache()


@dataclass(frozen=True, slots=True)
class SharedHistory:
    ts_start: int
    as_of_utc: int
    tz: ZoneInfo
    per_active_mean: bool
    const_offset: int | None
    dense_load: NDArray[np.float64]
    dense_entities: NDArray[np.float64]
    dense_z: NDArray[np.float64]
    local_day: NDArray[np.int64]
    day_type: NDArray[np.int8]
    tod_slot: NDArray[np.int16]
    last_valid: NDArray[np.int32]
    day_origin: int
    n_days: int
    day_grid_z: NDArray[np.float64]
    day_grid_ts: NDArray[np.int64]
    day_is_weekend: NDArray[np.bool_]
    grid_has_nan: bool


@dataclass(frozen=True, slots=True)
class CausalProfiles:
    prof_stack: NDArray[np.float64]
    has_prof: NDArray[np.bool_]
    day_ckpt: NDArray[np.int32]
    sigma_dev: NDArray[np.float64]
    sigma_diff: NDArray[np.float64]
    eps_by_day: NDArray[np.float64]


def _utc_offset_seconds(ts_utc: int, tz: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(ts_utc, tz=tz).utcoffset()
    return 0 if offset is None else int(offset.total_seconds())


def _local_slot_for_ts(ts_utc: int, tz: ZoneInfo) -> tuple[int, int]:
    local_sec = ts_utc + _utc_offset_seconds(ts_utc, tz)
    tod_slot = (local_sec % _SECONDS_PER_DAY) // INTERVAL_SECONDS
    day_type = 1 if ((local_sec // _SECONDS_PER_DAY) + 3) % 7 >= 5 else 0
    return day_type, tod_slot


def _extract_dense_arrays(history: SeriesHistory) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    pts = history.points
    ts_start = pts[0].timestamp_utc
    n_steps = (history.as_of_utc - ts_start) // INTERVAL_SECONDS + 1
    if len(pts) == n_steps and pts[-1].timestamp_utc == history.as_of_utc:
        loads = np.array([math.nan if p.load_kw is None else p.load_kw for p in pts], dtype=np.float64)
        ents = np.fromiter(map(_GET_ENT, pts), dtype=np.float64, count=n_steps)
        return ts_start, loads, ents
    loads = np.full(n_steps, np.nan, dtype=np.float64)
    ents = np.zeros(n_steps, dtype=np.float64)
    for pt in pts:
        if pt.load_kw is not None:
            idx = (pt.timestamp_utc - ts_start) // INTERVAL_SECONDS
            loads[idx] = pt.load_kw
            ents[idx] = float(pt.active_entities)
    return ts_start, loads, ents


def _check_constant_offset(ts_start: int, n_steps: int, tz: ZoneInfo) -> int | None:
    if tz.key == "UTC":
        return 0
    first_off = _utc_offset_seconds(ts_start, tz)
    end_ts = ts_start + (n_steps - 1) * INTERVAL_SECONDS
    probe = ts_start + 7 * _SECONDS_PER_DAY
    while probe < end_ts:
        if _utc_offset_seconds(probe, tz) != first_off:
            return None
        probe += 7 * _SECONDS_PER_DAY
    return first_off if _utc_offset_seconds(end_ts, tz) == first_off else None


def _project_grid_time(
    ts_start: int, n_steps: int, tz: ZoneInfo
) -> tuple[int | None, NDArray[np.int64], NDArray[np.int8], NDArray[np.int16]]:
    const_off = _check_constant_offset(ts_start, n_steps, tz)
    if const_off is not None:
        local_sec = ts_start + const_off + np.arange(n_steps, dtype=np.int64) * INTERVAL_SECONDS
        local_day = local_sec // _SECONDS_PER_DAY
        tod_i16 = ((local_sec - local_day * _SECONDS_PER_DAY) // INTERVAL_SECONDS).astype(np.int16)
        day_type = (((local_day + 3) % 7) >= 5).astype(np.int8)
        return const_off, local_day, day_type, tod_i16
    buckets, tod = _local_slots_grid(ts_start, n_steps, tz)
    tod_i16 = tod.astype(np.int16)
    day_type = (buckets >= _SLOTS_PER_DAY).astype(np.int8)
    local_day = np.empty(n_steps, dtype=np.int64)
    cur_day = (ts_start + _utc_offset_seconds(ts_start, tz)) // _SECONDS_PER_DAY
    wraps = np.flatnonzero(tod_i16[1:] < tod_i16[:-1]) + 1
    prev = 0
    for w in wraps.tolist():
        local_day[prev:w] = cur_day
        cur_day += 1
        prev = w
    local_day[prev:] = cur_day
    return None, local_day, day_type, tod_i16


def _reshape_const_offset_grid(
    values: NDArray[np.float64],
    ts_start: int,
    const_off: int,
    day_origin: int,
    n_days: int,
    base_ts_grid: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    total = n_days * _SLOTS_PER_DAY
    lead = ((ts_start + const_off) - day_origin * _SECONDS_PER_DAY) // INTERVAL_SECONDS
    if lead == 0 and values.size == total:
        grid_v = np.ascontiguousarray(values.reshape(n_days, _SLOTS_PER_DAY).T)
    else:
        buf = np.full(total, np.nan, dtype=np.float64)
        end = min(total, lead + values.size)
        src_lo, dst_lo = max(0, -lead), max(0, lead)
        buf[dst_lo:end] = values[src_lo : src_lo + (end - dst_lo)]
        grid_v = np.ascontiguousarray(buf.reshape(n_days, _SLOTS_PER_DAY).T)
    if base_ts_grid is None:
        base_ts = day_origin * _SECONDS_PER_DAY - const_off
        slot_idx = np.arange(n_days, dtype=np.int64)[None, :] * _SLOTS_PER_DAY + np.arange(_SLOTS_PER_DAY, dtype=np.int64)[:, None]
        base_ts_grid = base_ts + slot_idx * INTERVAL_SECONDS
    grid_ts = base_ts_grid if not bool(np.isnan(grid_v).any()) else np.where(np.isfinite(grid_v), base_ts_grid, -1)
    return grid_v, grid_ts


def _build_day_grids(
    ts_start: int,
    const_off: int | None,
    local_day: NDArray[np.int64],
    tod_slot: NDArray[np.int16],
    dense_z: NDArray[np.float64],
) -> tuple[int, int, NDArray[np.float64], NDArray[np.int64], NDArray[np.bool_], bool]:
    if const_off is not None:
        day_origin = int(local_day[0])
        n_days = int(local_day[-1]) - day_origin + 1
        is_weekend = ((np.arange(day_origin, day_origin + n_days) + 3) % 7) >= 5
        grid_z, grid_ts = _reshape_const_offset_grid(dense_z, ts_start, const_off, day_origin, n_days)
        return day_origin, n_days, grid_z, grid_ts, is_weekend, bool(np.isnan(grid_z).any())
    valid_idx = np.flatnonzero(np.isfinite(dense_z))
    day_origin = int(local_day[valid_idx[0]])
    n_days = int(local_day[valid_idx[-1]]) - day_origin + 1
    is_weekend = ((np.arange(day_origin, day_origin + n_days) + 3) % 7) >= 5
    flat = tod_slot[valid_idx].astype(np.int64) * n_days + (local_day[valid_idx] - day_origin)
    total = _SLOTS_PER_DAY * n_days
    counts = np.bincount(flat, minlength=total).reshape(_SLOTS_PER_DAY, n_days)
    sums = np.bincount(flat, weights=dense_z[valid_idx], minlength=total).reshape(_SLOTS_PER_DAY, n_days)
    has_nan = bool((counts == 0).any())
    grid_z = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan) if has_nan else sums / counts
    grid_ts_flat = np.full(total, -1, dtype=np.int64)
    grid_ts_flat[flat] = ts_start + valid_idx.astype(np.int64) * INTERVAL_SECONDS
    return day_origin, n_days, grid_z, grid_ts_flat.reshape(_SLOTS_PER_DAY, n_days), is_weekend, has_nan


def build_shared_history(context: ForecastContext) -> SharedHistory | None:
    if not context.target.points or context.target.latest_valid is None:
        return None
    tz = ZoneInfo(context.timezone)
    ts_start, loads, ents = _extract_dense_arrays(context.target)
    all_valid = bool((ents > 0.0).all()) and not bool(np.isnan(loads).any())
    dense_z = loads / ents if all_valid else np.where(ents > 0.0, loads / np.where(ents > 0.0, ents, 1.0), np.nan)
    if not all_valid and not bool(np.isfinite(dense_z).any()):
        return None
    const_off, local_day, day_type, tod_slot = _project_grid_time(ts_start, loads.size, tz)
    idx_range = np.arange(loads.size, dtype=np.int32)
    last_valid = idx_range if all_valid else np.maximum.accumulate(np.where(np.isfinite(loads), idx_range, -1))
    day_origin, n_days, grid_z, grid_ts, is_wkend, has_nan = _build_day_grids(
        ts_start, const_off, local_day, tod_slot, dense_z
    )
    return SharedHistory(
        ts_start, context.as_of_utc, tz, context.series.level == "per_active_mean", const_off,
        loads, ents, dense_z, local_day, day_type, tod_slot, last_valid,
        day_origin, n_days, grid_z, grid_ts, is_wkend, has_nan,
    )


def _prefix_sigma_from_abs(
    abs_mat: NDArray[np.float64],
    *,
    use_neighbors: bool,
    fallback: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    n_days = abs_mat.shape[1]
    fin = np.isfinite(abs_mat)
    csum = np.zeros((_SLOTS_PER_DAY, n_days + 1), dtype=np.float64)
    ccnt = np.zeros((_SLOTS_PER_DAY, n_days + 1), dtype=np.int32)
    np.cumsum(np.where(fin, abs_mat, 0.0), axis=1, out=csum[:, 1:])
    np.cumsum(fin.astype(np.int32), axis=1, out=ccnt[:, 1:])
    if use_neighbors:
        csum = np.roll(csum, 1, axis=0) + csum + np.roll(csum, -1, axis=0)
        ccnt = np.roll(ccnt, 1, axis=0) + ccnt + np.roll(ccnt, -1, axis=0)
    raw = np.where(ccnt >= 3, _MAD_MEAN_TO_SIGMA * (csum / np.maximum(ccnt, 1)), np.nan)
    gc_sum = np.concatenate(([0.0], np.cumsum(np.sum(np.where(fin, abs_mat, 0.0), axis=0))))
    gc_cnt = np.concatenate(([0], np.cumsum(np.sum(fin, axis=0))))
    glob_sig = np.where(gc_cnt > 0, _MAD_MEAN_TO_SIGMA * (gc_sum / np.maximum(gc_cnt, 1)), 0.0)
    base_fb = fallback.T if fallback is not None else np.ones((_SLOTS_PER_DAY, n_days + 1), dtype=np.float64)
    floor = np.where(glob_sig[None, :] > 0.0, 0.25 * glob_sig[None, :], base_fb)
    filled = np.where(np.isfinite(raw), raw, np.where(glob_sig[None, :] > 0.0, glob_sig[None, :], base_fb))
    return np.maximum(filled, floor).T


def _causal_day_checkpoints(day_origin: int, n_days: int) -> tuple[set[int], NDArray[np.int32]]:
    day_ckpt = np.zeros(n_days + 1, dtype=np.int32)
    ckpts: set[int] = set()
    last = 0
    for k in range(1, n_days + 1):
        if k == 1 or k == n_days or ((day_origin + k) % 7 == 0):
            last = k
            ckpts.add(k)
        day_ckpt[k] = last
    return ckpts, day_ckpt


def build_causal_profiles(hist: SharedHistory) -> CausalProfiles:
    ckpts, day_ckpt = _causal_day_checkpoints(hist.day_origin, hist.n_days)
    prof_stack, has_prof = _build_causal_profiles(hist.day_grid_z, hist.day_is_weekend, ckpts, hist.grid_has_nan)
    abs_dev = np.full((_SLOTS_PER_DAY, hist.n_days), np.nan, dtype=np.float64)
    if hist.n_days > 1:
        cks = day_ckpt[1 : hist.n_days]
        wk = hist.day_is_weekend[1:].astype(np.int8)
        abs_dev[:, 1:] = np.where(has_prof[cks][None, :], np.abs(hist.day_grid_z[:, 1:] - prof_stack[cks, wk].T), np.nan)
    abs_diff = np.empty_like(hist.day_grid_z)
    abs_diff[1:, :] = np.abs(hist.day_grid_z[1:, :] - hist.day_grid_z[:-1, :])
    abs_diff[0, 0] = np.nan
    if hist.n_days > 1:
        abs_diff[0, 1:] = np.abs(hist.day_grid_z[0, 1:] - hist.day_grid_z[-1, :-1])
    sigma_diff = _prefix_sigma_from_abs(abs_diff, use_neighbors=False)
    sigma_dev = _prefix_sigma_from_abs(abs_dev, use_neighbors=True, fallback=sigma_diff)
    eps_by_day = np.full(hist.n_days + 1, 1e-12, dtype=np.float64)
    for k in ckpts:
        if has_prof[k]:
            eps_by_day[k] = max(1e-12, 0.05 * float(np.nanmean(np.abs(prof_stack[k]))))
    return CausalProfiles(prof_stack, has_prof, day_ckpt, sigma_dev, sigma_diff, eps_by_day)


def _scan_chunks_quantile(
    order: NDArray[np.intp],
    u_s: NDArray[np.float64],
    v_s: NDArray[np.float64],
    left: NDArray[np.int32],
    right: NDArray[np.int32],
    thresh: NDArray[np.float64],
    *,
    reverse: bool,
) -> NDArray[np.float64]:
    n, m = u_s.size, left.size
    out = np.full(m, np.nan, dtype=np.float64)
    acc = np.zeros(m, dtype=np.float64)
    found = np.zeros(m, dtype=np.bool_)
    pos, chunk = (n if reverse else 0), 32
    while ((pos > 0) if reverse else (pos < n)) and not bool(found.all()):
        lo, hi = (max(0, pos - chunk), pos) if reverse else (pos, min(n, pos + chunk))
        sl = slice(hi - 1, lo - 1 if lo > 0 else None, -1) if reverse else slice(lo, hi)
        ord_c, v_c, u_c = order[sl], v_s[sl], u_s[sl]
        undone = np.flatnonzero(~found)
        in_c = (ord_c[None, :] >= left[undone, None]) & (ord_c[None, :] < right[undone, None])
        cum = acc[undone, None] + np.cumsum(np.where(in_c, v_c[None, :], 0.0), axis=1)
        hit = (cum > thresh[undone, None]) & in_c if reverse else (cum >= thresh[undone, None]) & in_c
        any_hit = hit.any(axis=1)
        if bool(any_hit.any()):
            out[undone[any_hit]] = u_c[np.argmax(hit[any_hit], axis=1)]
            found[undone[any_hit]] = True
        acc[undone] = cum[:, -1]
        pos, chunk = (lo if reverse else hi), min(256, chunk * 2)
    return out


def _sliding_weighted_quantile(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    left: NDArray[np.int32],
    right: NDArray[np.int32],
    target_quantile: float,
) -> NDArray[np.float64]:
    out = np.full(left.size, np.nan, dtype=np.float64)
    active = right > left
    if u.size == 0 or not bool(active.any()):
        return out
    pref_v = np.empty(u.size + 1, dtype=np.float64)
    pref_v2 = np.empty(u.size + 1, dtype=np.float64)
    pref_v[0] = pref_v2[0] = 0.0
    np.cumsum(v, out=pref_v[1:])
    np.cumsum(v * v, out=pref_v2[1:])
    la, ra = left[active], right[active]
    sum_w = pref_v[ra] - pref_v[la]
    n_eff = (sum_w * sum_w) / np.maximum(pref_v2[ra] - pref_v2[la], 1e-300)
    q_adj = np.minimum(1.0, target_quantile * (1.0 + 1.0 / n_eff))
    order = np.argsort(u, kind="mergesort")
    reverse = target_quantile >= 0.5
    thresh = (1.0 - q_adj) * sum_w if reverse else q_adj * sum_w
    out[active] = _scan_chunks_quantile(order, u[order], v[order], la, ra, thresh, reverse=reverse)
    return out


def eval_persistence(
    hist: SharedHistory, eval_idx: NDArray[np.int32], req_origin_utc: int
) -> tuple[NDArray[np.float64], float | None]:
    lv = hist.last_valid[eval_idx]
    stale = (eval_idx - lv) * INTERVAL_SECONDS
    ok = (lv >= 0) & (stale <= _PERSISTENCE_MAX_STALENESS)
    eval_preds = np.where(ok, hist.dense_load[np.maximum(lv, 0)], np.nan)
    cur_lv = int(hist.last_valid[-1])
    if cur_lv < 0:
        return eval_preds, None
    cur_stale = req_origin_utc - (hist.ts_start + cur_lv * INTERVAL_SECONDS)
    if cur_stale > _PERSISTENCE_MAX_STALENESS:
        return eval_preds, None
    return eval_preds, float(hist.dense_load[cur_lv])


def _extract_diurnal_windows(
    hist: SharedHistory,
    profiles: CausalProfiles,
    prof_ck: NDArray[np.int32],
    win_ends: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    win_idx = win_ends[:, None] - np.arange(_DIURNAL_RATIO_STEPS - 1, -1, -1, dtype=np.int32)[None, :]
    all_in = (int(win_idx.min()) >= 0 and int(win_idx.max()) < hist.dense_z.size) if win_idx.size else True
    if all_in and not hist.grid_has_nan:
        z_win = hist.dense_z[win_idx]
        s_win = profiles.prof_stack[prof_ck[:, None], hist.day_type[win_idx], hist.tod_slot[win_idx]]
        return z_win, s_win, False
    in_b = (win_idx >= 0) & (win_idx < hist.dense_z.size)
    safe = np.clip(win_idx, 0, hist.dense_z.size - 1)
    z_win = np.where(in_b, hist.dense_z[safe], np.nan)
    s_win = np.where(
        in_b & ~np.isnan(z_win),
        profiles.prof_stack[prof_ck[:, None], hist.day_type[safe], hist.tod_slot[safe]],
        np.nan,
    )
    return z_win, s_win, True


def _diurnal_point_batch(
    hist: SharedHistory,
    profiles: CausalProfiles,
    prof_ck: NDArray[np.int32],
    win_ends: NDArray[np.int32],
    tgt_dt: NDArray[np.int8],
    tgt_slot: NDArray[np.int16],
    gamma: float,
) -> NDArray[np.float64]:
    z_win, s_win, need_nan = _extract_diurnal_windows(hist, profiles, prof_ck, win_ends)
    y_rec, _ = _row_median_and_count(z_win, check_nan=need_nan)
    s_rec, _ = _row_median_and_count(s_win, check_nan=need_nan)
    s_tgt = profiles.prof_stack[prof_ck, tgt_dt, tgt_slot]
    eps = profiles.eps_by_day[prof_ck]
    mult = (s_rec > eps) & (s_tgt > eps) & (y_rec > 0.0)
    ratio = np.clip(np.where(mult, y_rec, 1.0) / np.where(mult, s_rec, 1.0), _DIURNAL_MIN_RATIO, _DIURNAL_MAX_RATIO)
    return np.where(mult, s_tgt * np.power(ratio, gamma), s_tgt + (y_rec - s_rec) * gamma)


def _select_diurnal_cal_origins(
    hist: SharedHistory, profiles: CausalProfiles, eval_idx: NDArray[np.int32], h_steps: int
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    s_max = (hist.dense_z.size - 1) - h_steps
    if s_max < 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, empty
    stride = _DIURNAL_CAL_STRIDE // INTERVAL_SECONDS
    min_q = int(eval_idx[0]) if eval_idx.size else (hist.dense_z.size - 1)
    s_min = max(0, min_q - _DIURNAL_CAL_WINDOW // INTERVAL_SECONDS)
    start_s = s_min + (s_max - s_min) % stride
    s_idx = np.arange(start_s, s_max + 1, stride, dtype=np.int32)
    lv = hist.last_valid[s_idx]
    day_k = (hist.local_day[s_idx] - hist.day_origin).astype(np.int32)
    keep = (
        np.isfinite(hist.dense_z[s_idx + h_steps]) & (lv >= 0)
        & ((s_idx - lv) * INTERVAL_SECONDS <= _PERSISTENCE_MAX_STALENESS)
        & (day_k >= 2) & (day_k <= hist.n_days)
    )
    s_idx, lv, day_k = s_idx[keep], lv[keep], day_k[keep]
    prof_ck = profiles.day_ckpt[day_k]
    has_p = profiles.has_prof[prof_ck]
    s_idx, lv, day_k, prof_ck = s_idx[has_p], lv[has_p], day_k[has_p], prof_ck[has_p]
    win_ends = np.where((s_idx - lv) < _DIURNAL_RATIO_STEPS, s_idx, lv).astype(np.int32)
    return s_idx, win_ends, day_k, prof_ck


def _reuse_cached_points(
    q_idx_vi: NDArray[np.int32], cal_s: NDArray[np.int32], cal_pts: NDArray[np.float64], is_last: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    out = np.full(q_idx_vi.size, np.nan, dtype=np.float64)
    hit = np.zeros(q_idx_vi.size, dtype=np.bool_)
    if cal_s.size == 0:
        return out, hit
    pos = np.searchsorted(cal_s, q_idx_vi)
    in_r = (pos < cal_s.size) & (~is_last)
    safe_p = np.minimum(pos, cal_s.size - 1)
    hit = in_r & (cal_s[safe_p] == q_idx_vi)
    out[hit] = cal_pts[safe_p[hit]]
    return out, hit


def eval_diurnal_ratio(
    hist: SharedHistory,
    profiles: CausalProfiles,
    eval_idx: NDArray[np.int32],
    request: ForecastRequest,
) -> tuple[NDArray[np.float64], float | None]:
    h_steps = request.horizon_steps
    gamma = 0.5 ** (request.horizon_seconds / _DIURNAL_DAMP_HL)
    cal_s, cal_we, cal_dk, cal_ck = _select_diurnal_cal_origins(hist, profiles, eval_idx, h_steps)
    if cal_s.size < _DIURNAL_MIN_CAL:
        return np.full(eval_idx.size, np.nan, dtype=np.float64), None
    cal_t = cal_s + h_steps
    cal_zhat = _diurnal_point_batch(hist, profiles, cal_ck, cal_we, hist.day_type[cal_t], hist.tod_slot[cal_t], gamma)
    u_cal = (hist.dense_z[cal_t] - cal_zhat) / profiles.sigma_dev[cal_dk, hist.tod_slot[cal_t]]
    v_cal = np.exp(math.log(2.0) * ((cal_t - cal_t[-1]).astype(np.float64) * INTERVAL_SECONDS / _DIURNAL_WEIGHT_HL))
    q_idx = np.append(eval_idx, np.int32(hist.dense_z.size - 1))
    left = np.searchsorted(cal_s, q_idx - _DIURNAL_CAL_WINDOW // INTERVAL_SECONDS, side="left").astype(np.int32)
    right = np.searchsorted(cal_t, q_idx, side="right").astype(np.int32)
    enough = (right - left) >= _DIURNAL_MIN_CAL
    q_u = np.full(q_idx.size, np.nan, dtype=np.float64)
    if bool(enough.any()):
        q_u[enough] = _sliding_weighted_quantile(u_cal, v_cal, left[enough], right[enough], request.target_quantile)
    return _finalize_diurnal_queries(hist, profiles, eval_idx, q_u, cal_s, cal_zhat, request, gamma)


def _prepare_profile_queries(
    hist: SharedHistory, profiles: CausalProfiles, eval_idx: NDArray[np.int32], request: ForecastRequest
) -> tuple[
    NDArray[np.int32], NDArray[np.int32], NDArray[np.int64], NDArray[np.int32],
    NDArray[np.int32], NDArray[np.bool_], NDArray[np.int8], NDArray[np.int16],
]:
    q_idx = np.append(eval_idx, np.int32(hist.dense_z.size - 1))
    lv = hist.last_valid[q_idx]
    cur_ts = hist.ts_start + q_idx.astype(np.int64) * INTERVAL_SECONDS
    cur_ts[-1] = request.origin_utc
    stale = cur_ts - (hist.ts_start + np.maximum(lv, 0).astype(np.int64) * INTERVAL_SECONDS)
    dk = np.clip((hist.local_day[q_idx] - hist.day_origin).astype(np.int32), 0, hist.n_days)
    dk[-1] = hist.n_days
    ck = profiles.day_ckpt[dk]
    valid = (lv >= 0) & (stale <= _PERSISTENCE_MAX_STALENESS) & (dk >= 1) & profiles.has_prof[ck]
    cur_dt, cur_slot = _local_slot_for_ts(request.target_utc, hist.tz)
    tgt_dt = np.append(hist.day_type[eval_idx + request.horizon_steps], np.int8(cur_dt))
    tgt_slot = np.append(hist.tod_slot[eval_idx + request.horizon_steps], np.int16(cur_slot))
    return q_idx, lv, stale, dk, ck, valid, tgt_dt, tgt_slot


def _finalize_diurnal_queries(
    hist: SharedHistory,
    profiles: CausalProfiles,
    eval_idx: NDArray[np.int32],
    q_u: NDArray[np.float64],
    cal_s: NDArray[np.int32],
    cal_zhat: NDArray[np.float64],
    request: ForecastRequest,
    gamma: float,
) -> tuple[NDArray[np.float64], float | None]:
    q_idx, lv, _stale, dk, ck, base_valid, tgt_dt, tgt_slot = _prepare_profile_queries(hist, profiles, eval_idx, request)
    valid = base_valid & np.isfinite(q_u)
    preds = np.full(q_idx.size, np.nan, dtype=np.float64)
    if bool(valid.any()):
        vi = np.flatnonzero(valid)
        z_pt, hit = _reuse_cached_points(q_idx[vi], cal_s, cal_zhat, vi == q_idx.size - 1)
        if not bool(hit.all()):
            m = np.flatnonzero(~hit)
            win_ends = np.where((q_idx[vi[m]] - lv[vi[m]]) < _DIURNAL_RATIO_STEPS, q_idx[vi[m]], lv[vi[m]]).astype(np.int32)
            z_pt[m] = _diurnal_point_batch(hist, profiles, ck[vi[m]], win_ends, tgt_dt[vi[m]], tgt_slot[vi[m]], gamma)
        preds[vi] = (z_pt + q_u[vi] * profiles.sigma_dev[dk[vi], tgt_slot[vi]]) * hist.dense_entities[lv[vi]]
    return preds[:-1], (float(preds[-1]) if np.isfinite(preds[-1]) else None)


def _ramp_constants(h_eff: int) -> tuple[float, float, float]:
    h_steps = h_eff // INTERVAL_SECONDS
    ramp_f = _RAMP_PHI * (1.0 - _RAMP_PHI**h_steps) / (1.0 - _RAMP_PHI)
    return math.exp(-h_eff / _RAMP_TAU_RAMP), ramp_f, math.exp(-h_eff / _RAMP_TAU_LEVEL)


def _select_ramp_cal_origins(
    hist: SharedHistory, profiles: CausalProfiles, eval_idx: NDArray[np.int32], h_steps: int
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    s_max = (hist.dense_z.size - 1) - h_steps
    stride = _RAMP_STRIDE // INTERVAL_SECONDS
    min_q = int(eval_idx[0]) if eval_idx.size else (hist.dense_z.size - 1)
    s_min = max(0, min_q - _RAMP_LOOKBACK // INTERVAL_SECONDS)
    start_s = s_min + (s_max - s_min) % stride if s_max >= s_min else s_max + 1
    if s_max < start_s:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, empty
    cal_s = np.arange(start_s, s_max + 1, stride, dtype=np.int32)
    cal_t = cal_s + h_steps
    cal_dk = (hist.local_day[cal_s] - hist.day_origin).astype(np.int32)
    ok = np.isfinite(hist.dense_z[cal_s]) & np.isfinite(hist.dense_z[cal_t]) & (cal_dk >= 1) & (cal_dk <= hist.n_days)
    cal_s, cal_t, cal_dk = cal_s[ok], cal_t[ok], cal_dk[ok]
    cal_ck = profiles.day_ckpt[cal_dk]
    ok_p = profiles.has_prof[cal_ck]
    return cal_s[ok_p], cal_t[ok_p], cal_dk[ok_p], cal_ck[ok_p]


def eval_ramp_blended_seasonal(
    hist: SharedHistory,
    profiles: CausalProfiles,
    eval_idx: NDArray[np.int32],
    request: ForecastRequest,
) -> tuple[NDArray[np.float64], float | None]:
    cal_s, cal_t, cal_dk, cal_ck = _select_ramp_cal_origins(hist, profiles, eval_idx, request.horizon_steps)
    blend_w, ramp_f, lvl_d = _ramp_constants(request.horizon_seconds)
    q_idx = np.append(eval_idx, np.int32(hist.dense_z.size - 1))
    z_q, cal_yhat = _ramp_calibration_quantiles(
        hist, profiles, cal_s, cal_t, cal_dk, cal_ck, q_idx, blend_w, ramp_f, lvl_d, request.target_quantile
    )
    return _finalize_ramp_queries(hist, profiles, eval_idx, z_q, cal_s, cal_yhat, request, blend_w, ramp_f, lvl_d)


def _ramp_calibration_quantiles(
    hist: SharedHistory,
    profiles: CausalProfiles,
    cal_s: NDArray[np.int32],
    cal_t: NDArray[np.int32],
    cal_dk: NDArray[np.int32],
    cal_ck: NDArray[np.int32],
    q_idx: NDArray[np.int32],
    blend_w: float,
    ramp_f: float,
    lvl_d: float,
    target_quantile: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if cal_s.size == 0:
        return np.zeros(q_idx.size, dtype=np.float64), np.empty(0, dtype=np.float64)
    slopes = _theil_sen_slopes(
        hist.dense_z, cal_s.astype(np.intp), _RAMP_SLOPE_STEPS, _TS_DIFF_MAT, _TS_PAIR_I, _TS_PAIR_J, _TS_INV_DT
    )
    y_o, y_t = hist.dense_z[cal_s], hist.dense_z[cal_t]
    s_o = profiles.prof_stack[cal_ck, hist.day_type[cal_s], hist.tod_slot[cal_s]]
    s_t = profiles.prof_stack[cal_ck, hist.day_type[cal_t], hist.tod_slot[cal_t]]
    y_hat = blend_w * (y_o + slopes * ramp_f) + (1.0 - blend_w) * (s_t + (y_o - s_o) * lvl_d)
    u_cal = (y_t - y_hat) / profiles.sigma_diff[cal_dk, hist.tod_slot[cal_t]]
    v_cal = np.exp(math.log(2.0) * ((cal_t - cal_t[-1]).astype(np.float64) * INTERVAL_SECONDS / _RAMP_WEIGHT_HL))
    left = np.searchsorted(cal_s, q_idx - _RAMP_LOOKBACK // INTERVAL_SECONDS, side="left").astype(np.int32)
    right = np.searchsorted(cal_t, q_idx, side="right").astype(np.int32)
    z_q = _sliding_weighted_quantile(u_cal, v_cal, left, right, target_quantile)
    return np.where(np.isfinite(z_q), z_q, 0.0), y_hat


def _compute_ramp_points(
    hist: SharedHistory,
    profiles: CausalProfiles,
    lv_m: NDArray[np.int32],
    ck_m: NDArray[np.int32],
    tgt_dt_m: NDArray[np.int8],
    tgt_slot_m: NDArray[np.int16],
    blend_w: float,
    ramp_f: float,
    lvl_d: float,
    stale_m: NDArray[np.int64],
    horizon_seconds: int,
) -> NDArray[np.float64]:
    slopes = _theil_sen_slopes(
        hist.dense_z, lv_m.astype(np.intp), _RAMP_SLOPE_STEPS, _TS_DIFF_MAT, _TS_PAIR_I, _TS_PAIR_J, _TS_INV_DT
    )
    y_l = hist.dense_z[lv_m]
    s_l = profiles.prof_stack[ck_m, hist.day_type[lv_m], hist.tod_slot[lv_m]]
    s_t = profiles.prof_stack[ck_m, tgt_dt_m, tgt_slot_m]
    y_hat = blend_w * (y_l + slopes * ramp_f) + (1.0 - blend_w) * (s_t + (y_l - s_l) * lvl_d)
    for k in np.flatnonzero(stale_m > 0).tolist():
        bw, rf, ld = _ramp_constants(horizon_seconds + int(stale_m[k]))
        y_hat[k] = bw * (y_l[k] + slopes[k] * rf) + (1.0 - bw) * (s_t[k] + (y_l[k] - s_l[k]) * ld)
    return y_hat


def _finalize_ramp_queries(
    hist: SharedHistory,
    profiles: CausalProfiles,
    eval_idx: NDArray[np.int32],
    z_q: NDArray[np.float64],
    cal_s: NDArray[np.int32],
    cal_yhat: NDArray[np.float64],
    request: ForecastRequest,
    blend_w: float,
    ramp_f: float,
    lvl_d: float,
) -> tuple[NDArray[np.float64], float | None]:
    q_idx, lv, stale, dk, ck, valid, tgt_dt, tgt_slot = _prepare_profile_queries(hist, profiles, eval_idx, request)
    preds = np.full(q_idx.size, np.nan, dtype=np.float64)
    if bool(valid.any()):
        vi = np.flatnonzero(valid)
        y_hat, hit = _reuse_cached_points(q_idx[vi], cal_s, cal_yhat, (vi == q_idx.size - 1) | (stale[vi] > 0))
        if not bool(hit.all()):
            m = np.flatnonzero(~hit)
            y_hat[m] = _compute_ramp_points(
                hist, profiles, lv[vi[m]], ck[vi[m]], tgt_dt[vi[m]], tgt_slot[vi[m]],
                blend_w, ramp_f, lvl_d, stale[vi[m]], request.horizon_seconds,
            )
        preds[vi] = (y_hat + profiles.sigma_diff[dk[vi], tgt_slot[vi]] * z_q[vi]) * hist.dense_entities[lv[vi]]
    return preds[:-1], (float(preds[-1]) if np.isfinite(preds[-1]) else None)


def _day_non_overlap_counts(mask_3d: NDArray[np.bool_], h_steps: int) -> NDArray[np.int32]:
    if h_steps >= 2 * _PRQ_HALF_SLOTS:
        any_d = mask_3d.any(axis=1)
        both = mask_3d[:, 0, :] & mask_3d[:, -1, :] if h_steps == 2 * _PRQ_HALF_SLOTS else np.zeros_like(any_d)
        return any_d.astype(np.int32) + both.astype(np.int32)
    n_u, n_w, n_d = mask_3d.shape
    counts = np.zeros((n_u, n_d), dtype=np.int32)
    next_free = np.zeros((n_u, n_d), dtype=np.int32)
    for w in range(n_w):
        take = mask_3d[:, w, :] & (w >= next_free)
        counts += take.astype(np.int32)
        next_free = np.where(take, w + h_steps, next_free)
    return counts


def _build_delta_day_grid(
    hist: SharedHistory, deltas: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    if hist.const_offset is not None:
        base_ts = hist.day_grid_ts if not hist.grid_has_nan else None
        return _reshape_const_offset_grid(deltas, hist.ts_start, hist.const_offset, hist.day_origin, hist.n_days, base_ts)
    valid = np.flatnonzero(np.isfinite(deltas))
    total = _SLOTS_PER_DAY * hist.n_days
    flat = hist.tod_slot[valid].astype(np.int64) * hist.n_days + (hist.local_day[valid] - hist.day_origin)
    d_grid = np.full(total, np.nan, dtype=np.float64)
    ts_grid = np.full(total, -1, dtype=np.int64)
    d_grid[flat] = deltas[valid]
    ts_grid[flat] = hist.ts_start + valid.astype(np.int64) * INTERVAL_SECONDS
    return d_grid.reshape(_SLOTS_PER_DAY, hist.n_days), ts_grid.reshape(_SLOTS_PER_DAY, hist.n_days)


def _apply_partial_day_bounds(
    vals_u: NDArray[np.float64],
    ts_u: NDArray[np.int64],
    fin_u: NDArray[np.bool_],
    inv_u: NDArray[np.intp],
    lo_s: NDArray[np.int64],
    hi_s: NDArray[np.int64],
    partial: NDArray[np.bool_],
    eff_max: NDArray[np.float64],
    eff_cnt: NDArray[np.int32],
    h_steps_non_overlap: int | None,
) -> None:
    if not bool(partial.any()):
        return
    pr, pd = np.nonzero(partial)
    pu = inv_u[pr]
    pm = (ts_u[pu, :, pd] >= lo_s[pr, 0][:, None]) & (ts_u[pu, :, pd] <= hi_s[pr, 0][:, None]) & fin_u[pu, :, pd]
    eff_max[pr, pd] = np.max(np.where(pm, vals_u[pu, :, pd], -np.inf), axis=1)
    eff_cnt[pr, pd] = (
        _day_non_overlap_counts(pm[:, :, None], h_steps_non_overlap)[:, 0]
        if h_steps_non_overlap is not None
        else np.sum(pm, axis=1, dtype=np.int32)
    )


def _daily_window_max_and_count(
    vals_u: NDArray[np.float64],
    ts_u: NDArray[np.int64],
    inv_u: NDArray[np.intp],
    lo_s: NDArray[np.int64],
    hi_s: NDArray[np.int64],
    *,
    h_steps_non_overlap: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    fin_u = np.isfinite(vals_u)
    day_max_u = np.max(np.where(fin_u, vals_u, -np.inf), axis=1)
    day_cnt_u = (
        _day_non_overlap_counts(fin_u, h_steps_non_overlap)
        if h_steps_non_overlap is not None
        else np.sum(fin_u, axis=1, dtype=np.int32)
    )
    min_q = np.min(np.where(fin_u, ts_u, np.iinfo(np.int64).max), axis=1)[inv_u]
    max_q = np.max(np.where(fin_u, ts_u, -1), axis=1)[inv_u]
    full_in = (min_q >= lo_s) & (max_q <= hi_s) & (max_q >= 0)
    partial = (~full_in) & (max_q >= lo_s) & (min_q <= hi_s) & (max_q >= 0)
    eff_max = np.where(full_in, day_max_u[inv_u], -np.inf)
    eff_cnt = np.where(full_in, day_cnt_u[inv_u], 0)
    _apply_partial_day_bounds(vals_u, ts_u, fin_u, inv_u, lo_s, hi_s, partial, eff_max, eff_cnt, h_steps_non_overlap)
    return eff_max, eff_cnt


def _select_stratified_max(
    eff_max: NDArray[np.float64],
    eff_cnt: NDArray[np.int32],
    query_wknd: NDArray[np.bool_],
    day_is_weekend: NDArray[np.bool_],
    min_samples: int,
) -> NDArray[np.float64]:
    same_dt = day_is_weekend[None, :] == query_wknd[:, None]
    typed_cnt = np.sum(np.where(same_dt, eff_cnt, 0), axis=1)
    use_typed = typed_cnt >= min_samples
    tot_cnt = np.where(use_typed, typed_cnt, np.sum(eff_cnt, axis=1))
    chosen_max = np.max(np.where(use_typed[:, None] & ~same_dt, -np.inf, eff_max), axis=1)
    return np.where((tot_cnt >= min_samples) & np.isfinite(chosen_max), chosen_max, np.nan)


def _prq_general_quantiles(
    d_u: NDArray[np.float64],
    ts_u: NDArray[np.int64],
    inv_u: NDArray[np.intp],
    q_asof: NDArray[np.int64],
    orig_wknd: NDArray[np.bool_],
    day_is_weekend: NDArray[np.bool_],
    h_steps: int,
    h_sec: int,
    target_quantile: float,
) -> NDArray[np.float64]:
    out = np.full(q_asof.size, np.nan, dtype=np.float64)
    for i in range(q_asof.size):
        u = int(inv_u[i])
        lo_s, hi_s = int(q_asof[i]) + INTERVAL_SECONDS - _PRQ_LOOKBACK, int(q_asof[i]) - h_sec
        all_m = (ts_u[u] >= lo_s) & (ts_u[u] <= hi_s) & np.isfinite(d_u[u])
        typed_m = all_m & (day_is_weekend[None, :] == bool(orig_wknd[i]))
        t_neff = int(_day_non_overlap_counts(typed_m[None, :, :], h_steps).sum())
        if t_neff >= _PRQ_MIN_SAMPLES:
            chosen_m, n_eff = typed_m, t_neff
        else:
            a_neff = int(_day_non_overlap_counts(all_m[None, :, :], h_steps).sum())
            if a_neff < _PRQ_MIN_SAMPLES:
                continue
            chosen_m, n_eff = all_m, a_neff
        out[i] = float(np.quantile(d_u[u][chosen_m], min(1.0, target_quantile * (1.0 + 1.0 / n_eff))))
    return out


def _gather_unique_slot_slices(
    grid: NDArray[np.float64], ts_grid: NDArray[np.int64], slots: NDArray[np.int16], half_window: int
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.intp]]:
    uniq, inv = np.unique(slots, return_inverse=True)
    rows = (uniq[:, None].astype(np.int32) + np.arange(-half_window, half_window + 1, dtype=np.int32)[None, :]) % _SLOTS_PER_DAY
    return grid[rows, :], ts_grid[rows, :], inv


def _compute_prq_deltas(
    hist: SharedHistory,
    d_grid: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    eval_idx: NDArray[np.int32],
    q_asof: NDArray[np.int64],
    request: ForecastRequest,
) -> NDArray[np.float64]:
    h_steps, h_sec = request.horizon_steps, request.horizon_seconds
    cur_dt, cur_slot = _local_slot_for_ts(request.origin_utc, hist.tz)
    d_u, ts_u, inv_u = _gather_unique_slot_slices(
        d_grid, ts_grid, np.append(hist.tod_slot[eval_idx], np.int16(cur_slot)), _PRQ_HALF_SLOTS
    )
    orig_wknd = np.append(hist.day_type[eval_idx] == 1, cur_dt == 1)
    max_neff = min(hist.n_days, 36) * ((2 * _PRQ_HALF_SLOTS) // max(1, h_steps) + 1)
    if request.target_quantile * (1.0 + 1.0 / max_neff) >= 1.0:
        eff_max, eff_cnt = _daily_window_max_and_count(
            d_u, ts_u, inv_u, (q_asof + INTERVAL_SECONDS - _PRQ_LOOKBACK)[:, None], (q_asof - h_sec)[:, None],
            h_steps_non_overlap=h_steps,
        )
        return _select_stratified_max(eff_max, eff_cnt, orig_wknd, hist.day_is_weekend, _PRQ_MIN_SAMPLES)
    return _prq_general_quantiles(d_u, ts_u, inv_u, q_asof, orig_wknd, hist.day_is_weekend, h_steps, h_sec, request.target_quantile)


def eval_persistence_residual_quantile(
    hist: SharedHistory, eval_idx: NDArray[np.int32], request: ForecastRequest
) -> tuple[NDArray[np.float64], float | None]:
    h_steps = request.horizon_steps
    use_norm = not hist.per_active_mean
    series = hist.dense_z if use_norm else hist.dense_load
    if series.size <= h_steps:
        return np.full(eval_idx.size, np.nan, dtype=np.float64), None
    deltas = series[h_steps:] - series[:-h_steps]
    if not bool(np.isfinite(deltas).any()):
        return np.full(eval_idx.size, np.nan, dtype=np.float64), None
    d_grid, ts_grid = _build_delta_day_grid(hist, deltas)
    q_idx = np.append(eval_idx, np.int32(hist.dense_z.size - 1))
    lv = hist.last_valid[q_idx]
    q_asof = hist.ts_start + q_idx.astype(np.int64) * INTERVAL_SECONDS
    q_orig = q_asof.copy()
    q_orig[-1] = request.origin_utc
    stale = q_orig - (hist.ts_start + np.maximum(lv, 0).astype(np.int64) * INTERVAL_SECONDS)
    q_delta = _compute_prq_deltas(hist, d_grid, ts_grid, eval_idx, q_asof, request)
    ok = (lv >= 0) & (stale <= _PERSISTENCE_MAX_STALENESS) & np.isfinite(q_delta)
    scale = hist.dense_entities[np.maximum(lv, 0)] if use_norm else np.ones(q_idx.size, dtype=np.float64)
    preds = np.where(ok, hist.dense_load[np.maximum(lv, 0)] + q_delta * scale, np.nan)
    return preds[:-1], (float(preds[-1]) if np.isfinite(preds[-1]) else None)


def _sq_general_quantiles(
    z_u: NDArray[np.float64],
    ts_u: NDArray[np.int64],
    inv_u: NDArray[np.intp],
    q_orig: NDArray[np.int64],
    q_asof: NDArray[np.int64],
    tgt_wknd: NDArray[np.bool_],
    day_is_weekend: NDArray[np.bool_],
    target_quantile: float,
) -> NDArray[np.float64]:
    out = np.full(q_orig.size, np.nan, dtype=np.float64)
    for i in range(q_orig.size):
        u = int(inv_u[i])
        lo_s, hi_s = max(0, int(q_orig[i]) - _SQ_LOOKBACK), int(q_asof[i])
        all_m = (ts_u[u] >= lo_s) & (ts_u[u] <= hi_s) & np.isfinite(z_u[u])
        typed_m = all_m & (day_is_weekend[None, :] == bool(tgt_wknd[i]))
        chosen_m = typed_m if int(typed_m.sum()) >= _SQ_MIN_SAMPLES else all_m
        if int(chosen_m.sum()) < _SQ_MIN_SAMPLES:
            continue
        vals = z_u[u][chosen_m]
        ages = (int(q_orig[i]) - ts_u[u][chosen_m]).astype(np.float64)
        w = np.power(2.0, -(ages - float(np.min(ages))) / _SQ_HALF_LIFE_SEC)
        sum_w = float(np.sum(w))
        q_adj = min(1.0, target_quantile * (1.0 + float(np.sum(w * w)) / (sum_w * sum_w)))
        if q_adj >= 1.0:
            out[i] = float(np.max(vals))
        else:
            order = np.argsort(vals, kind="mergesort")
            out[i] = float(vals[order[min(int(np.searchsorted(np.cumsum(w[order]), q_adj * sum_w, side="left")), vals.size - 1)]])
    return out


def eval_seasonal_quantile(
    hist: SharedHistory, eval_idx: NDArray[np.int32], request: ForecastRequest
) -> tuple[NDArray[np.float64], float | None]:
    q_idx = np.append(eval_idx, np.int32(hist.dense_z.size - 1))
    lv = hist.last_valid[q_idx]
    q_asof = hist.ts_start + q_idx.astype(np.int64) * INTERVAL_SECONDS
    q_orig = q_asof.copy()
    q_orig[-1] = request.origin_utc
    cur_dt, cur_slot = _local_slot_for_ts(request.target_utc, hist.tz)
    z_u, ts_u, inv_u = _gather_unique_slot_slices(
        hist.day_grid_z, hist.day_grid_ts,
        np.append(hist.tod_slot[eval_idx + request.horizon_steps], np.int16(cur_slot)), _SQ_SLOT_WINDOW,
    )
    tgt_wknd = np.append(hist.day_type[eval_idx + request.horizon_steps] == 1, cur_dt == 1)
    max_samples = min(hist.n_days, 43) * (2 * _SQ_SLOT_WINDOW + 1)
    if request.target_quantile * (1.0 + 1.0 / max_samples) >= 1.0:
        eff_max, eff_cnt = _daily_window_max_and_count(
            z_u, ts_u, inv_u, np.maximum(0, q_orig - _SQ_LOOKBACK)[:, None], q_asof[:, None],
            h_steps_non_overlap=None,
        )
        q_val = _select_stratified_max(eff_max, eff_cnt, tgt_wknd, hist.day_is_weekend, _SQ_MIN_SAMPLES)
    else:
        q_val = _sq_general_quantiles(z_u, ts_u, inv_u, q_orig, q_asof, tgt_wknd, hist.day_is_weekend, request.target_quantile)
    preds = np.where((lv >= 0) & np.isfinite(q_val), q_val * hist.dense_entities[np.maximum(lv, 0)], np.nan)
    return preds[:-1], (float(preds[-1]) if np.isfinite(preds[-1]) else None)


def _slice_history(history: SeriesHistory, start_utc: int, as_of_utc: int) -> SeriesHistory:
    pts = history.points
    lo = bisect_left(pts, start_utc, key=_GET_TS)
    hi = bisect_right(pts, as_of_utc, lo=lo, key=_GET_TS)
    covs: list[tuple[str, tuple[CovariatePoint, ...]]] = []
    for name, cpts in history.covariates:
        clo = bisect_left(cpts, start_utc, key=_GET_TS)
        chi = bisect_right(cpts, as_of_utc, lo=clo, key=_GET_TS)
        covs.append((name, cpts[clo:chi]))
    eff_start = min(max(history.start_utc, start_utc), as_of_utc + INTERVAL_SECONDS)
    return SeriesHistory(history.series, eff_start, as_of_utc, pts[lo:hi], tuple(covs))


def slice_context_causal(context: ForecastContext, as_of_utc: int, lookback_seconds: int) -> ForecastContext:
    start_utc = max(0, as_of_utc + INTERVAL_SECONDS - lookback_seconds)
    target = _slice_history(context.target, start_utc, as_of_utc)
    children = tuple(_slice_history(ch, start_utc, as_of_utc) for ch in context.children)
    return ForecastContext(context.series, as_of_utc, context.timezone, target, children, context.cohort_size)


def eval_generic_member(
    member: Forecaster,
    context: ForecastContext,
    eval_origins: NDArray[np.int64],
    request: ForecastRequest,
) -> tuple[NDArray[np.float64], float | None]:
    lookback = member.spec.history.lookback_seconds
    preds = np.full(eval_origins.size, np.nan, dtype=np.float64)
    for i, origin in enumerate(eval_origins.tolist()):
        sub_ctx = slice_context_causal(context, origin, lookback)
        sub_req = ForecastRequest(origin, request.horizon_seconds, request.target_quantile)
        fc = member.predict(sub_ctx, sub_req)
        if fc is not None:
            preds[i] = fc.predicted_kw
    cur_fc = member.predict(context, request)
    return preds, (cur_fc.predicted_kw if cur_fc is not None else None)
