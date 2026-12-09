"""Shared DuckDB SQL quoting, cohort sizing, and disjoint hierarchy-span helpers.

User docs:
    Import `sql_quote`, `in_placeholders`, `query_cohort_size`,
    `ResolvedHierarchySpan`, `resolve_hierarchy_intervals`, `load_hier_map`,
    and `hier_join_clauses` to build safe, window-free DuckDB queries over
    unified `v_observations`, `v_covariates`, and `v_entities` views.

Maintainer docs:
    Leaf module inside `forecast_data.storage` depending only on
    `forecast_data.models` and Python stdlib (no import of `duckdb_store`,
    preserving a strict one-way DAG). Pre-resolving effective-dated
    `entity_hierarchy` rows into guaranteed-disjoint UTC spans loaded into temp
    table `_hier_map` eliminates per-row `AT TIME ZONE` and `QUALIFY` sorts.
"""
from __future__ import annotations

import pathlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from forecast_data.models import HierarchyEntry


@dataclass(frozen=True, slots=True)
class ResolvedHierarchySpan:
    """Disjoint half-open UTC `[eff_start_utc, eff_end_utc)` entity-to-group mapping."""

    entity_id: str
    group_key: str
    eff_start_utc: int
    eff_end_utc: int


def sql_quote(value: pathlib.Path | str) -> str:
    """Escape single quotes for SQL string literals (paths, IANA timezones)."""
    return str(value).replace("'", "''")


def in_placeholders(values: Sequence[object]) -> str:
    """Return a comma-separated `?` placeholder list matching `len(values)`."""
    return ", ".join("?" for _ in values)


def query_cohort_size(con: Any, source: str, cohort_before_utc: int) -> int:
    """Count entities for `source` with `first_seen_utc < cohort_before_utc`."""
    row = con.execute(
        "SELECT COUNT(entity_id) FROM v_entities WHERE source = ? "
        "AND first_seen_utc IS NOT NULL AND first_seen_utc < ?",
        [source, cohort_before_utc],
    ).fetchone()
    return 0 if row is None else int(row[0])


def _local_midnight_utc(day: date, zone: ZoneInfo) -> int:
    return int(datetime(day.year, day.month, day.day, 0, 0, tzinfo=zone, fold=0).timestamp())


def _clip_entry_to_window(
    entry: HierarchyEntry, zone: ZoneInfo, win_start_date: date, win_end_date: date, start_utc: int, end_utc: int
) -> tuple[int, int] | None:
    if not entry.include_in_parent_rollup or entry.start_date > win_end_date:
        return None
    if entry.end_date is not None and entry.end_date < win_start_date:
        return None
    lo = start_utc if entry.start_date <= win_start_date else max(start_utc, _local_midnight_utc(entry.start_date, zone))
    hi = (
        end_utc
        if (entry.end_date is None or entry.end_date >= win_end_date)
        else min(end_utc, _local_midnight_utc(entry.end_date + timedelta(days=1), zone))
    )
    return (lo, hi) if lo < hi else None


def _resolve_entity_spans(
    entity_id: str, candidates: list[tuple[date, str, int, int]], start_utc: int, end_utc: int
) -> list[ResolvedHierarchySpan]:
    # Precedence matches `ORDER BY start_date DESC, group_key ASC`; higher-priority rows claim UTC slices first.
    ordered = sorted(candidates, key=lambda c: (-c[0].toordinal(), c[1]))
    uncovered: list[tuple[int, int]] = [(start_utc, end_utc)]
    won: list[ResolvedHierarchySpan] = []
    for _, group_key, c_lo, c_hi in ordered:
        if not uncovered:
            break
        next_uncovered: list[tuple[int, int]] = []
        for u_lo, u_hi in uncovered:
            ov_lo, ov_hi = max(c_lo, u_lo), min(c_hi, u_hi)
            if ov_lo < ov_hi:
                won.append(ResolvedHierarchySpan(entity_id, group_key, ov_lo, ov_hi))
                if u_lo < ov_lo:
                    next_uncovered.append((u_lo, ov_lo))
                if ov_hi < u_hi:
                    next_uncovered.append((ov_hi, u_hi))
            else:
                next_uncovered.append((u_lo, u_hi))
        uncovered = next_uncovered
    return sorted(won, key=lambda s: s.eff_start_utc)


def resolve_hierarchy_intervals(
    entries: Sequence[HierarchyEntry], *, tz: str, start_utc: int, end_utc: int, keys: Sequence[str] = ()
) -> tuple[ResolvedHierarchySpan, ...]:
    """Resolve effective-dated hierarchy entries into guaranteed-disjoint UTC spans over `[start_utc, end_utc)`."""
    if start_utc >= end_utc or not entries:
        return ()
    zone = ZoneInfo(tz)
    win_start_date = datetime.fromtimestamp(start_utc, tz=zone).date()
    win_end_date = datetime.fromtimestamp(end_utc - 1, tz=zone).date()
    by_entity: dict[str, list[tuple[date, str, int, int]]] = defaultdict(list)
    for entry in entries:
        clipped = _clip_entry_to_window(entry, zone, win_start_date, win_end_date, start_utc, end_utc)
        if clipped is not None:
            by_entity[entry.entity_id].append((entry.start_date, entry.group_key, clipped[0], clipped[1]))
    key_set = set(keys)
    spans: list[ResolvedHierarchySpan] = []
    for entity_id in sorted(by_entity):
        for span in _resolve_entity_spans(entity_id, by_entity[entity_id], start_utc, end_utc):
            if not key_set or span.group_key in key_set:
                spans.append(span)
    return tuple(spans)


def load_hier_map(con: Any, spans: Sequence[ResolvedHierarchySpan]) -> None:
    """Create or replace DuckDB temp table `_hier_map` populated with `spans`."""
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _hier_map "
        "(entity_id VARCHAR, group_key VARCHAR, eff_start_utc BIGINT, eff_end_utc BIGINT)"
    )
    if spans:
        con.executemany(
            "INSERT INTO _hier_map VALUES (?, ?, ?, ?)",
            [(s.entity_id, s.group_key, s.eff_start_utc, s.eff_end_utc) for s in spans],
        )


def hier_join_clauses(
    spans: Sequence[ResolvedHierarchySpan], start_utc: int, end_utc: int, *, keyed: bool
) -> tuple[str, str, list[object]]:
    """Build `_hier_map` JOIN SQL and optional `entity_id IN (...)` pushdown predicate."""
    full_window = all(s.eff_start_utc <= start_utc and s.eff_end_utc >= end_utc for s in spans)
    join_sql = (
        "JOIN _hier_map h ON o.entity_id = h.entity_id"
        if full_window
        else "JOIN _hier_map h ON o.entity_id = h.entity_id AND o.timestamp_utc >= h.eff_start_utc AND o.timestamp_utc < h.eff_end_utc"
    )
    if not keyed:
        return join_sql, "", []
    entity_ids = sorted({s.entity_id for s in spans})
    return join_sql, f"AND o.entity_id IN ({in_placeholders(entity_ids)}) ", list(entity_ids)
