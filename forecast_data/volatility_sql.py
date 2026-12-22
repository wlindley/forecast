from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from forecast_data.models import INTERVAL_SECONDS
from forecast_data.storage.duckdb_store import ScopedDuckDbConnection
from forecast_data.volatility_models import SeriesVolatilityRow

QueryCon = duckdb.DuckDBPyConnection | ScopedDuckDbConnection

BASIC_SQL = (
    "SELECT group_key, COUNT(load_kw), MIN(load_kw), AVG(load_kw), stddev_pop(load_kw), MAX(load_kw), "
    "quantile_cont(load_kw, [0.50, 0.95, 0.99, 0.999]), "
    "100.0 * COUNT(*) FILTER (WHERE load_kw < 0) / NULLIF(COUNT(load_kw), 0), "
    "COALESCE(MIN(active_entities) FILTER (WHERE load_kw IS NOT NULL), 0), "
    "COALESCE(MAX(active_entities) FILTER (WHERE load_kw IS NOT NULL), 0) "
    "FROM _vol_base GROUP BY group_key"
)
GAP_SQL = (
    "WITH o AS (SELECT group_key, timestamp_utc, LAG(timestamp_utc) OVER (PARTITION BY group_key ORDER BY timestamp_utc) AS prev_ts "
    "FROM _vol_base WHERE load_kw IS NOT NULL) "
    "SELECT group_key, GREATEST(MIN(timestamp_utc) - ?, ? - MAX(timestamp_utc) - 300, COALESCE(MAX(timestamp_utc - prev_ts - 300), 0), 0) / 60.0 "
    "FROM o GROUP BY group_key"
)
LAG_SQL = (
    "WITH v AS (SELECT group_key, timestamp_utc, load_kw FROM _vol_base WHERE load_kw IS NOT NULL) "
    "SELECT a.group_key, "
    "100.0 * COUNT(*) FILTER (WHERE b5.load_kw IS NOT NULL AND a.load_kw = b5.load_kw) / NULLIF(COUNT(b5.load_kw), 0), "
    "quantile_cont(ABS(a.load_kw - b5.load_kw), 0.95) FILTER (WHERE b5.load_kw IS NOT NULL), "
    "quantile_cont(GREATEST(a.load_kw - b1.load_kw, 0.0), 0.99) FILTER (WHERE b1.load_kw IS NOT NULL), "
    "quantile_cont(ABS(a.load_kw - b24.load_kw), 0.95) FILTER (WHERE b24.load_kw IS NOT NULL), "
    "corr(a.load_kw, b1.load_kw) FILTER (WHERE b1.load_kw IS NOT NULL), "
    "corr(a.load_kw, b24.load_kw) FILTER (WHERE b24.load_kw IS NOT NULL) "
    "FROM v a "
    "LEFT JOIN v b5 ON b5.group_key = a.group_key AND b5.timestamp_utc = a.timestamp_utc - 300 "
    "LEFT JOIN v b1 ON b1.group_key = a.group_key AND b1.timestamp_utc = a.timestamp_utc - 3600 "
    "LEFT JOIN v b24 ON b24.group_key = a.group_key AND b24.timestamp_utc = a.timestamp_utc - 86400 "
    "GROUP BY a.group_key"
)
DIURNAL_SQL = (
    "WITH hr AS (SELECT b.group_key, m.local_hour, COUNT(b.load_kw) AS n_h, AVG(b.load_kw) AS mean_h "
    "FROM _vol_base b JOIN _hour_map m ON (b.timestamp_utc // 3600) * 3600 = m.hour_epoch "
    "WHERE b.load_kw IS NOT NULL GROUP BY b.group_key, m.local_hour), "
    "tot AS (SELECT group_key, COUNT(load_kw) AS n_all, AVG(load_kw) AS mean_all, var_pop(load_kw) AS var_all "
    "FROM _vol_base WHERE load_kw IS NOT NULL GROUP BY group_key) "
    "SELECT t.group_key, CASE WHEN t.var_all > 0 THEN SUM(h.n_h * POWER(h.mean_h - t.mean_all, 2)) / (t.n_all * t.var_all) ELSE NULL END "
    "FROM tot t JOIN hr h ON h.group_key = t.group_key GROUP BY t.group_key, t.n_all, t.var_all"
)


def _finite(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    num = float(val)  # type: ignore[arg-type]
    return num if math.isfinite(num) else None


def _clamp_r2(val: object) -> float | None:
    num = _finite(val)
    return None if num is None else min(1.0, max(0.0, num))


def load_hour_map(con: QueryCon, tz: str, start_utc: int, end_utc: int) -> None:
    zone = ZoneInfo(tz)
    first_hr = (start_utc // 3600) * 3600
    hours = list(range(first_hr, end_utc, 3600))
    con.execute("CREATE OR REPLACE TEMP TABLE _hour_map (hour_epoch BIGINT, local_hour TINYINT)")
    if hours:
        local_hours = [datetime.fromtimestamp(hr, tz=timezone.utc).astimezone(zone).hour for hr in hours]
        con.execute(
            "INSERT INTO _hour_map SELECT UNNEST(CAST(? AS BIGINT[])), UNNEST(CAST(? AS TINYINT[]))",
            [hours, local_hours],
        )


def _assemble_rows(
    basic: Sequence[tuple[Any, ...]],
    gaps: dict[str, float],
    lags: dict[str, tuple[Any, ...]],
    diurnal: dict[str, float | None],
    *,
    start_utc: int,
    end_utc: int,
    labels: dict[str, str],
    embedded: set[str],
) -> list[SeriesVolatilityRow]:
    expected = max(1, (end_utc - start_utc) // INTERVAL_SECONDS)
    full_gap = (end_utc - start_utc) / 60.0
    out: list[SeriesVolatilityRow] = []
    for r in basic:
        key = str(r[0])
        qs = r[6] if isinstance(r[6], (list, tuple)) and len(r[6]) == 4 else (None, None, None, None)
        lg = lags.get(key)
        out.append(SeriesVolatilityRow(
            key=key, label=labels.get(key, key), is_embedded=(key in embedded),
            expected_slots=expected, valid_slots=int(r[1]), max_gap_min=gaps.get(key, full_gap),
            flat_5m_pct=_finite(lg[1]) if lg else None, neg_slot_pct=_finite(r[7]),
            min_active_entities=float(r[8] or 0.0), max_active_entities=float(r[9] or 0.0),
            min_kw=_finite(r[2]), p50_kw=_finite(qs[0]), mean_kw=_finite(r[3]), std_kw=_finite(r[4]),
            p95_kw=_finite(qs[1]), p99_kw=_finite(qs[2]), p999_kw=_finite(qs[3]), max_kw=_finite(r[5]),
            step_5m_abs_p95_kw=_finite(lg[2]) if lg else None, ramp_1h_up_p99_kw=_finite(lg[3]) if lg else None,
            diff_24h_abs_p95_kw=_finite(lg[4]) if lg else None, r_1h=_finite(lg[5]) if lg else None,
            r_24h=_finite(lg[6]) if lg else None, diurnal_r2=diurnal.get(key),
        ))
    return out


def summarize_temp_base(
    con: QueryCon, *, start_utc: int, end_utc: int, include_diurnal: bool,
    labels: dict[str, str], embedded: set[str],
) -> list[SeriesVolatilityRow]:
    basic = con.execute(BASIC_SQL).fetchall()
    if not basic:
        return []
    gaps = {str(r[0]): float(r[1]) for r in con.execute(GAP_SQL, [start_utc, end_utc]).fetchall()}
    lags = {str(r[0]): r for r in con.execute(LAG_SQL).fetchall()}
    diurnal = {str(r[0]): _clamp_r2(r[1]) for r in con.execute(DIURNAL_SQL).fetchall()} if include_diurnal else {}
    return _assemble_rows(basic, gaps, lags, diurnal, start_utc=start_utc, end_utc=end_utc, labels=labels, embedded=embedded)
