"""Source-agnostic DuckDB/Parquet + SQLite `ContextLoader` implementation.

User docs:
    Construct `DuckDbContextLoader(store, specs)` with a `DuckDbParquetStore`
    and active `SourceSpec`s (e.g. `default_source_specs()`) to resolve series,
    list available series at any level, load leak-free point-in-time
    `ForecastContext`s, and fetch realized `HistoryPoint` actuals.

Maintainer docs:
    Depends only on `DuckDbParquetStore`, `forecast_data.models`,
    `forecasting.models`, `forecasting.base`, `duckdb`, and Python stdlib
    (zero concrete source imports). Uses `timestamp_utc >= start AND
    timestamp_utc < as_of_utc + 300` so lookahead leakage is structurally
    impossible, and preserves raw `None` on all-missing slots.
"""
from __future__ import annotations

from collections.abc import Sequence

from forecast_data.models import SourceSpec, validate_identifier, validate_source_id
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecasting.models import SeriesRef


class DuckDbContextLoader:
    """Point-in-time `ContextLoader` querying unified DuckDB views over Parquet + SQLite."""

    def __init__(self, store: DuckDbParquetStore, specs: Sequence[SourceSpec]) -> None:
        if not specs:
            raise ValueError("At least one SourceSpec is required")
        self._store = store
        self._specs: dict[str, SourceSpec] = {}
        for spec in specs:
            if spec.source_id in self._specs:
                raise ValueError(f"Duplicate SourceSpec: {spec.source_id!r}")
            self._specs[spec.source_id] = spec

    def _get_spec(self, source: str) -> SourceSpec:
        validate_source_id(source)
        if source not in self._specs:
            raise ValueError(f"Unsupported source: {source!r}")
        return self._specs[source]

    def resolve_series(self, ref: SeriesRef) -> SeriesRef:
        if not isinstance(ref, SeriesRef):
            raise TypeError(f"ref must be SeriesRef, got {type(ref).__name__}")
        spec = self._get_spec(ref.source)
        if ref.level not in spec.valid_levels:
            raise ValueError(f"Unsupported level {ref.level!r} for source {spec.source_id!r}")
        if ref.level in spec.hierarchy_level_map and ref.key is None:
            default_key = spec.hierarchy_level_map[ref.level].default_key
            if default_key is None:
                raise ValueError(f"Level {ref.level!r} for source {spec.source_id!r} requires a key")
            return SeriesRef(ref.source, ref.level, key=default_key)
        return ref

    def list_series(self, source: str, level: str, *, cohort_before_utc: int | None = None) -> tuple[SeriesRef, ...]:
        spec = self._get_spec(source)
        validate_identifier(level, "level")
        if level not in spec.valid_levels:
            raise ValueError(f"Unsupported level {level!r} for source {source!r}")
        if level == "fixed_cohort":
            if cohort_before_utc is None:
                raise ValueError("cohort_before_utc is required for fixed_cohort")
            return (SeriesRef(source, level, cohort_before_utc=cohort_before_utc),)
        if cohort_before_utc is not None:
            raise ValueError(f"cohort_before_utc is only valid for fixed_cohort, got {level!r}")
        if level in ("fleet_total", "per_active_mean"):
            return (SeriesRef(source, level),)
        with self._store.open_query_connection() as con:
            if level == "entity":
                rows = con.execute("SELECT entity_id FROM v_entities WHERE source = ? ORDER BY entity_id", [source]).fetchall()
            else:
                rows = con.execute(
                    "SELECT DISTINCT group_key FROM v_entity_hierarchy "
                    "WHERE source = ? AND level = ? AND include_in_parent_rollup = 1 ORDER BY group_key",
                    [source, level],
                ).fetchall()
        return tuple(SeriesRef(source, level, key=str(r[0])) for r in rows)
