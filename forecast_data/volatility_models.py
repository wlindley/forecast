from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from forecast_data.models import validate_5m_timestamp, validate_source_id

ENTITY_SUMMARY_MAX_SPAN = 30 * 86400
AGGREGATE_SUMMARY_MAX_SPAN = 90 * 86400
DIURNAL_MIN_SPAN = 7 * 86400
DEFAULT_ELIGIBLE_COMPLETENESS_PCT = 80.0
ENTITY_CHUNK_SIZE = 50
OVERVIEW_METRIC_FIELDS: tuple[str, ...] = (
    "p50_kw", "load_factor", "neg_slot_pct", "completeness_pct", "max_gap_min", "flat_5m_pct",
    "cv_5m", "p95_to_p50", "p99_to_p50", "p999_to_p50", "peak_to_p50", "upper_tail_ratio",
    "step_5m_abs_p95_pct", "ramp_1h_up_p99_pct", "r_1h", "r_24h", "diurnal_r2", "diff_24h_abs_p95_pct",
)


def _pos_ratio(num: float | None, denom: float | None, scale: float = 1.0) -> float | None:
    if num is None or denom is None or denom <= 0.0:
        return None
    val = scale * num / denom
    return val if math.isfinite(val) else None


def _percentile(sorted_vals: Sequence[float], q: float) -> float | None:
    n = len(sorted_vals)
    if n == 0:
        return None
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


@dataclass(frozen=True)
class LevelSummaryQuery:
    source: str
    levels: tuple[str, ...]
    start_utc: int
    end_utc: int
    cohort_before_utc: int | None = None

    def __post_init__(self) -> None:
        validate_source_id(self.source)
        validate_5m_timestamp(self.start_utc)
        validate_5m_timestamp(self.end_utc)
        if self.start_utc >= self.end_utc:
            raise ValueError(f"start_utc ({self.start_utc}) must be < end_utc ({self.end_utc})")
        deduped = tuple(dict.fromkeys(lvl.strip() for lvl in self.levels if lvl and lvl.strip()))
        if not deduped:
            raise ValueError("At least one level is required")
        span = self.end_utc - self.start_utc
        if "entity" in deduped and span > ENTITY_SUMMARY_MAX_SPAN:
            raise ValueError(f"Entity summary span exceeds {ENTITY_SUMMARY_MAX_SPAN // 86400}d cap")
        if span > AGGREGATE_SUMMARY_MAX_SPAN:
            raise ValueError(f"Summary span exceeds {AGGREGATE_SUMMARY_MAX_SPAN // 86400}d cap")
        object.__setattr__(self, "levels", deduped)


@dataclass(frozen=True)
class SeriesVolatilityRow:
    key: str
    label: str
    is_embedded: bool
    expected_slots: int
    valid_slots: int
    max_gap_min: float
    flat_5m_pct: float | None
    neg_slot_pct: float | None
    min_active_entities: float
    max_active_entities: float
    min_kw: float | None
    p50_kw: float | None
    mean_kw: float | None
    std_kw: float | None
    p95_kw: float | None
    p99_kw: float | None
    p999_kw: float | None
    max_kw: float | None
    step_5m_abs_p95_kw: float | None
    ramp_1h_up_p99_kw: float | None
    diff_24h_abs_p95_kw: float | None
    r_1h: float | None
    r_24h: float | None
    diurnal_r2: float | None

    @property
    def completeness_pct(self) -> float:
        return 0.0 if self.expected_slots <= 0 else min(100.0, 100.0 * self.valid_slots / self.expected_slots)

    @property
    def load_factor(self) -> float | None:
        return _pos_ratio(self.mean_kw, self.max_kw)

    @property
    def cv_5m(self) -> float | None:
        return _pos_ratio(self.std_kw, self.mean_kw)

    @property
    def p95_to_p50(self) -> float | None:
        return _pos_ratio(self.p95_kw, self.p50_kw)

    @property
    def p99_to_p50(self) -> float | None:
        return _pos_ratio(self.p99_kw, self.p50_kw)

    @property
    def p999_to_p50(self) -> float | None:
        return _pos_ratio(self.p999_kw, self.p50_kw)

    @property
    def peak_to_p50(self) -> float | None:
        return _pos_ratio(self.max_kw, self.p50_kw)

    @property
    def upper_tail_ratio(self) -> float | None:
        if self.p999_kw is None or self.p95_kw is None or self.p50_kw is None:
            return None
        return _pos_ratio(self.p999_kw - self.p50_kw, self.p95_kw - self.p50_kw)

    @property
    def step_5m_abs_p95_pct(self) -> float | None:
        return _pos_ratio(self.step_5m_abs_p95_kw, self.p50_kw, 100.0)

    @property
    def ramp_1h_up_p99_pct(self) -> float | None:
        return _pos_ratio(self.ramp_1h_up_p99_kw, self.p50_kw, 100.0)

    @property
    def diff_24h_abs_p95_pct(self) -> float | None:
        return _pos_ratio(self.diff_24h_abs_p95_kw, self.p50_kw, 100.0)

    def to_dict(self) -> dict[str, object]:
        item = asdict(self)
        for name in OVERVIEW_METRIC_FIELDS:
            if name not in item:
                item[name] = getattr(self, name)
        return item


@dataclass(frozen=True)
class MetricDistribution:
    median: float | None
    p10: float | None
    p90: float | None


@dataclass(frozen=True)
class LevelOverviewSummary:
    total_keys: int
    eligible_keys: int
    incomplete_keys: int
    neg_p50_keys: int
    embedded_keys: int
    metrics: dict[str, MetricDistribution]


@dataclass(frozen=True)
class LevelSummaryResult:
    source: str
    level: str
    start_utc: int
    end_utc: int
    timezone: str
    guarded: bool
    overview: LevelOverviewSummary
    rows: tuple[SeriesVolatilityRow, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source, "level": self.level, "start_utc": self.start_utc,
            "end_utc": self.end_utc, "timezone": self.timezone, "guarded": self.guarded,
            "overview": asdict(self.overview), "rows": [r.to_dict() for r in self.rows],
        }


def _is_eligible_row(row: SeriesVolatilityRow, *, level: str, min_completeness_pct: float) -> bool:
    if level == "entity" and row.is_embedded:
        return False
    return row.completeness_pct >= min_completeness_pct and row.p50_kw is not None and row.p50_kw > 0.0


def summarize_level_rows(
    rows: Sequence[SeriesVolatilityRow], *, level: str, min_completeness_pct: float = DEFAULT_ELIGIBLE_COMPLETENESS_PCT
) -> LevelOverviewSummary:
    incomplete = sum(1 for r in rows if r.completeness_pct < min_completeness_pct)
    neg_p50 = sum(1 for r in rows if r.p50_kw is None or r.p50_kw <= 0.0)
    embedded = sum(1 for r in rows if r.is_embedded)
    eligible = [r for r in rows if _is_eligible_row(r, level=level, min_completeness_pct=min_completeness_pct)]
    sample = list(rows) if len(rows) == 1 else eligible
    metrics: dict[str, MetricDistribution] = {}
    for field in OVERVIEW_METRIC_FIELDS:
        vals = sorted(float(v) for r in sample if (v := getattr(r, field)) is not None and math.isfinite(float(v)))
        metrics[field] = MetricDistribution(_percentile(vals, 0.50), _percentile(vals, 0.10), _percentile(vals, 0.90))
    return LevelOverviewSummary(len(rows), len(eligible), incomplete, neg_p50, embedded, metrics)
