from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int

DEFAULT_COVERAGE_WINDOW_SECONDS = 7 * 86400
DEFAULT_MIN_COVERAGE_RATIO = 0.85
DEFAULT_MIN_REFERENCE_ENTITIES = 10
DEFAULT_BATCH_MIN_ITEMS = 10
DEFAULT_MAX_FAILURE_RATIO = 0.15


def _require_ratio(value: object, name: str, *, allow_zero: bool) -> float:
    ratio = require_finite_float(value, name)
    lower_ok = ratio >= 0.0 if allow_zero else ratio > 0.0
    if not (lower_ok and ratio <= 1.0):
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bound}, got {value!r}")
    return ratio


@dataclass(frozen=True, slots=True)
class SqlPredicate:
    where_sql: str
    params: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.where_sql, "where_sql")
        object.__setattr__(self, "params", tuple(self.params))


@dataclass(frozen=True, slots=True)
class SqlFragment:
    sql: str
    params: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty_str(self.sql, "sql")
        object.__setattr__(self, "params", tuple(self.params))


class ObservationCleaner(ABC):

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def is_valid_load(
        self, load_kw: float, *, entity_id: str = "", timestamp_utc: int = 0
    ) -> bool: ...

    def sql_violation_predicate(self) -> SqlPredicate | None:
        return None


@dataclass(frozen=True)
class LoadBoundsCleaner(ObservationCleaner):
    min_load_kw: float | None = None
    max_load_kw: float | None = None
    rule_name: str = "load_bounds"
    entity_id: str | None = None

    def __post_init__(self) -> None:
        require_non_empty_str(self.rule_name, "rule_name")
        if self.entity_id is not None:
            object.__setattr__(self, "entity_id", require_non_empty_str(self.entity_id, "entity_id", trimmed=True))
        if self.min_load_kw is None and self.max_load_kw is None:
            raise ValueError("LoadBoundsCleaner requires min_load_kw, max_load_kw, or both")
        lo = None if self.min_load_kw is None else require_finite_float(self.min_load_kw, "min_load_kw")
        hi = None if self.max_load_kw is None else require_finite_float(self.max_load_kw, "max_load_kw")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"min_load_kw ({lo}) must be <= max_load_kw ({hi})")
        object.__setattr__(self, "min_load_kw", lo)
        object.__setattr__(self, "max_load_kw", hi)

    @property
    def name(self) -> str:
        return self.rule_name

    def is_valid_load(
        self, load_kw: float, *, entity_id: str = "", timestamp_utc: int = 0
    ) -> bool:
        del timestamp_utc
        if self.entity_id is not None and entity_id != self.entity_id:
            return True
        if isinstance(load_kw, bool) or not math.isfinite(load_kw):
            return False
        if self.min_load_kw is not None and load_kw < self.min_load_kw:
            return False
        if self.max_load_kw is not None and load_kw > self.max_load_kw:
            return False
        return True

    def sql_violation_predicate(self) -> SqlPredicate:
        clauses: list[str] = []
        params: list[object] = []
        if self.min_load_kw is not None:
            clauses.append("load_kw < ?")
            params.append(self.min_load_kw)
        if self.max_load_kw is not None:
            clauses.append("load_kw > ?")
            params.append(self.max_load_kw)
        cond = f"({' OR '.join(clauses)})" if len(clauses) > 1 else clauses[0]
        if self.entity_id is not None:
            return SqlPredicate(f"NOT is_missing AND entity_id = ? AND {cond}", (self.entity_id, *params))
        return SqlPredicate(f"NOT is_missing AND {cond}", tuple(params))


@dataclass(frozen=True)
class BatchFailurePolicy:
    min_items: int = DEFAULT_BATCH_MIN_ITEMS
    max_failure_ratio: float = DEFAULT_MAX_FAILURE_RATIO

    def __post_init__(self) -> None:
        require_pos_int(self.min_items, "min_items")
        ratio = _require_ratio(self.max_failure_ratio, "max_failure_ratio", allow_zero=True)
        object.__setattr__(self, "max_failure_ratio", ratio)

    def exceeds_threshold(self, attempted: int, failed: int) -> bool:
        if attempted < self.min_items or attempted <= 0 or failed <= 0:
            return False
        return (failed / attempted) > self.max_failure_ratio


class SeriesGuard(ABC):

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def applies_to_level(self, level: str) -> bool: ...

    @abstractmethod
    def scan_padding_seconds(self, level: str) -> int: ...

    @abstractmethod
    def build_cte_body(
        self, input_cte: str, *, include_group_key: bool, interval_seconds: int
    ) -> SqlFragment: ...


@dataclass(frozen=True)
class TrailingCoverageGuard(SeriesGuard):
    levels: tuple[str, ...] = ("fleet_total",)
    window_seconds: int = DEFAULT_COVERAGE_WINDOW_SECONDS
    min_coverage_ratio: float = DEFAULT_MIN_COVERAGE_RATIO
    min_reference_entities: int = DEFAULT_MIN_REFERENCE_ENTITIES
    rule_name: str = "trailing_coverage"

    def __post_init__(self) -> None:
        require_non_empty_str(self.rule_name, "rule_name")
        if not self.levels:
            raise ValueError("TrailingCoverageGuard requires at least one level")
        normalized = tuple(require_non_empty_str(lvl, "level") for lvl in self.levels)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate level names in TrailingCoverageGuard")
        object.__setattr__(self, "levels", normalized)
        require_pos_int(self.window_seconds, "window_seconds")
        ratio = _require_ratio(self.min_coverage_ratio, "min_coverage_ratio", allow_zero=False)
        object.__setattr__(self, "min_coverage_ratio", ratio)
        require_pos_int(self.min_reference_entities, "min_reference_entities")

    @property
    def name(self) -> str:
        return self.rule_name

    def applies_to_level(self, level: str) -> bool:
        return level in self.levels

    def scan_padding_seconds(self, level: str) -> int:
        return self.window_seconds if self.applies_to_level(level) else 0

    def build_cte_body(
        self, input_cte: str, *, include_group_key: bool, interval_seconds: int
    ) -> SqlFragment:
        require_pos_int(interval_seconds, "interval_seconds")
        grp = "group_key, " if include_group_key else ""
        part = "PARTITION BY group_key " if include_group_key else ""
        sql = (
            f"SELECT timestamp_utc, {grp}"
            "CASE WHEN _ref_active >= ? AND active_entities < ? * _ref_active "
            "THEN NULL ELSE load_kw END AS load_kw, active_entities "
            f"FROM (SELECT timestamp_utc, {grp}load_kw, active_entities, "
            "MEDIAN(active_entities) FILTER (WHERE active_entities > 0) OVER ("
            f"{part}ORDER BY timestamp_utc RANGE BETWEEN {self.window_seconds} PRECEDING "
            f"AND {interval_seconds} PRECEDING) AS _ref_active FROM {input_cte})"
        )
        return SqlFragment(sql, (self.min_reference_entities, self.min_coverage_ratio))


def _validate_unique_named(items: Sequence[object], cls: type[object], label: str) -> None:
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, cls):
            raise TypeError(f"{label} entries must be {cls.__name__}, got {type(item).__name__}")
        item_name = getattr(item, "name")
        require_non_empty_str(item_name, f"{label} name")
        if item_name in seen:
            raise ValueError(f"Duplicate {label} name: {item_name!r}")
        seen.add(item_name)


@dataclass(frozen=True)
class SourceHygienePolicy:
    observation_cleaners: tuple[ObservationCleaner, ...] = ()
    series_guards: tuple[SeriesGuard, ...] = ()
    poll_failure_policy: BatchFailurePolicy | None = None
    reconcile_failure_policy: BatchFailurePolicy | None = None

    def __post_init__(self) -> None:
        cleaners, guards = tuple(self.observation_cleaners), tuple(self.series_guards)
        _validate_unique_named(cleaners, ObservationCleaner, "observation_cleaners")
        _validate_unique_named(guards, SeriesGuard, "series_guards")
        if self.poll_failure_policy is not None and not isinstance(self.poll_failure_policy, BatchFailurePolicy):
            raise TypeError("poll_failure_policy must be BatchFailurePolicy or None")
        if self.reconcile_failure_policy is not None and not isinstance(self.reconcile_failure_policy, BatchFailurePolicy):
            raise TypeError("reconcile_failure_policy must be BatchFailurePolicy or None")
        object.__setattr__(self, "observation_cleaners", cleaners)
        object.__setattr__(self, "series_guards", guards)

    def is_valid_load(self, load_kw: float, *, entity_id: str = "", timestamp_utc: int = 0) -> bool:
        return all(c.is_valid_load(load_kw, entity_id=entity_id, timestamp_utc=timestamp_utc) for c in self.observation_cleaners)

    def guards_for_level(self, level: str) -> tuple[SeriesGuard, ...]:
        return tuple(g for g in self.series_guards if g.applies_to_level(level))

    def series_scan_padding_seconds(self, level: str) -> int:
        return max((g.scan_padding_seconds(level) for g in self.series_guards), default=0)


@dataclass(frozen=True)
class CleanerRuleReport:
    rule_name: str
    flagged_rows: int


@dataclass(frozen=True)
class SourceHygieneReport:
    source: str
    dry_run: bool
    cleaners_applied: tuple[str, ...]
    partitions_scanned: int
    partitions_modified: int
    parquet_rows_flagged: int
    sqlite_rows_flagged: int
    by_rule: tuple[CleanerRuleReport, ...] = ()

    @property
    def total_rows_flagged(self) -> int:
        return self.parquet_rows_flagged + self.sqlite_rows_flagged


def combine_violation_predicates(cleaners: Sequence[ObservationCleaner]) -> SqlPredicate | None:
    if not cleaners:
        return None
    preds: list[SqlPredicate] = []
    for cleaner in cleaners:
        pred = cleaner.sql_violation_predicate()
        if pred is None:
            return None
        preds.append(pred)
    if len(preds) == 1:
        return preds[0]
    where_sql = " OR ".join(f"({p.where_sql})" for p in preds)
    params = tuple(param for p in preds for param in p.params)
    return SqlPredicate(where_sql, params)


def wrap_guarded_5m_sql(
    base_sql: str,
    base_params: Sequence[object],
    guards: Sequence[SeriesGuard],
    start_utc: int,
    end_utc: int,
    *,
    include_group_key: bool,
    interval_seconds: int = 300,
) -> tuple[str, list[object]]:
    if not guards:
        return base_sql, list(base_params)
    ctes = [f"_g0 AS ({base_sql})"]
    params: list[object] = list(base_params)
    for idx, guard in enumerate(guards, start=1):
        frag = guard.build_cte_body(f"_g{idx - 1}", include_group_key=include_group_key, interval_seconds=interval_seconds)
        ctes.append(f"_g{idx} AS ({frag.sql})")
        params.extend(frag.params)
    grp = "group_key, " if include_group_key else ""
    sql = (
        f"WITH {', '.join(ctes)} "
        f"SELECT timestamp_utc, {grp}load_kw, active_entities FROM _g{len(guards)} "
        "WHERE timestamp_utc >= ? AND timestamp_utc < ?"
    )
    params.extend((start_utc, end_utc))
    return sql, params
