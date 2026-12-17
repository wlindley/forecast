from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from forecast_common.validation import require_finite_float, require_non_empty_str, require_pos_int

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

    def __post_init__(self) -> None:
        require_non_empty_str(self.rule_name, "rule_name")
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
        del entity_id, timestamp_utc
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
