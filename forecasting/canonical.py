from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import re
from typing import Final
from zoneinfo import ZoneInfo

from forecast_common.validation import require_non_empty_str, require_non_neg_int
from forecast_data import validate_5m_timestamp
from forecasting.models import SeriesRef, require_aligned_span

CANONICAL_TIMEZONE: Final[str] = "America/Los_Angeles"
HORIZON_1H_SECONDS: Final[int] = 3600
HORIZON_1W_SECONDS: Final[int] = 7 * 86400
HORIZON_1M_SECONDS: Final[int] = 30 * 86400
CANONICAL_HORIZON_SECONDS: Final[int] = HORIZON_1H_SECONDS
CANONICAL_TARGET_QUANTILE: Final[float] = 0.999
PACIFIC_ZONE: Final[ZoneInfo] = ZoneInfo(CANONICAL_TIMEZONE)
_PACIFIC_WEEKEND_WEEKDAYS: Final[frozenset[int]] = frozenset({5, 6})
_HORIZON_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{0,15}$")


class ScheduleRuleError(ValueError):
    pass


class PromotionRole(str, Enum):

    GATING = "gating"
    WARMUP = "warmup"


@dataclass(frozen=True)
class CanonicalHorizon:

    slug: str
    horizon_seconds: int
    label: str
    short_label: str

    def __post_init__(self) -> None:
        if not isinstance(self.slug, str) or not _HORIZON_SLUG_RE.match(self.slug):
            raise ValueError(f"slug must match {_HORIZON_SLUG_RE.pattern}, got {self.slug!r}")
        require_aligned_span(self.horizon_seconds, "horizon_seconds", allow_zero=False)
        require_non_empty_str(self.label, "label", trimmed=True)
        require_non_empty_str(self.short_label, "short_label", trimmed=True)


CANONICAL_HORIZONS: Final[tuple[CanonicalHorizon, ...]] = (
    CanonicalHorizon("1h", HORIZON_1H_SECONDS, "1 Hour Ahead", "1h"),
    CanonicalHorizon("1w", HORIZON_1W_SECONDS, "1 Week Ahead", "1w"),
    CanonicalHorizon("1m", HORIZON_1M_SECONDS, "1 Month Ahead (30d)", "1m"),
)
CANONICAL_HORIZON_SECONDS_TUPLE: Final[tuple[int, ...]] = tuple(h.horizon_seconds for h in CANONICAL_HORIZONS)
_HORIZONS_BY_SECONDS: Final[dict[int, CanonicalHorizon]] = {h.horizon_seconds: h for h in CANONICAL_HORIZONS}
_HORIZONS_BY_SLUG: Final[dict[str, CanonicalHorizon]] = {h.slug: h for h in CANONICAL_HORIZONS}


def canonical_horizon_by_seconds(horizon_seconds: int) -> CanonicalHorizon | None:
    span = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    return _HORIZONS_BY_SECONDS.get(span)


def canonical_horizon_by_slug(slug: str) -> CanonicalHorizon | None:
    if not isinstance(slug, str):
        raise ValueError(f"slug must be str, got {type(slug).__name__}")
    return _HORIZONS_BY_SLUG.get(slug.strip().lower())


def parse_horizon_seconds(value: str | int) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return require_aligned_span(value, "horizon_seconds", allow_zero=False)
    if not isinstance(value, str):
        raise ValueError(f"horizon must be int or str, got {type(value).__name__}")
    token = value.strip().lower()
    known = _HORIZONS_BY_SLUG.get(token)
    if known is not None:
        return known.horizon_seconds
    try:
        parsed = int(token)
    except ValueError as exc:
        raise ValueError(f"unsupported horizon {value!r}") from exc
    return require_aligned_span(parsed, "horizon_seconds", allow_zero=False)


def format_horizon_slug(horizon_seconds: int) -> str:
    span = require_aligned_span(horizon_seconds, "horizon_seconds", allow_zero=False)
    known = _HORIZONS_BY_SECONDS.get(span)
    if known is not None:
        return known.slug
    if span % 86400 == 0:
        return f"{span // 86400}d"
    if span % 3600 == 0:
        return f"{span // 3600}h"
    return f"{span // 60}m"


@dataclass(frozen=True)
class CanonicalSeriesTarget:

    series: SeriesRef
    label: str
    short_label: str
    normalize_by_active_entities: bool | None = None
    promotion_role: PromotionRole = PromotionRole.GATING

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        require_non_empty_str(self.label, "label", trimmed=True)
        require_non_empty_str(self.short_label, "short_label", trimmed=True)
        if self.normalize_by_active_entities is not None and not isinstance(self.normalize_by_active_entities, bool):
            raise ValueError(
                f"normalize_by_active_entities must be bool or None, got {self.normalize_by_active_entities!r}"
            )
        if not isinstance(self.promotion_role, PromotionRole):
            raise ValueError(f"promotion_role must be PromotionRole, got {self.promotion_role!r}")

    @property
    def series_id(self) -> str:
        return self.series.canonical_id


CANONICAL_BENCHMARK_TARGETS: Final[tuple[CanonicalSeriesTarget, ...]] = (
    CanonicalSeriesTarget(
        series=SeriesRef("heatpump", "fleet_total"),
        label="Heatpump Fleet Total",
        short_label="Heatpump Fleet",
        normalize_by_active_entities=True,
        promotion_role=PromotionRole.GATING,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "total", key="NZ"),
        label="NZ National Grid Total",
        short_label="NZ Grid Total",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.GATING,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="Ashburton (Electricity Ashburton)"),
        label="NZ Region: Ashburton",
        short_label="NZ: Ashburton",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="Bay of Islands (Top Energy)"),
        label="NZ Region: Bay of Islands",
        short_label="NZ: Bay of Islands",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="King Country (The Lines Company)"),
        label="NZ Region: King Country",
        short_label="NZ: King Country",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="Marlborough (Marlborough Lines)"),
        label="NZ Region: Marlborough",
        short_label="NZ: Marlborough",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="Waitaki (Network Waitaki)"),
        label="NZ Region: Waitaki",
        short_label="NZ: Waitaki",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="Wellington (Wellington Electricity)"),
        label="NZ Region: Wellington",
        short_label="NZ: Wellington",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "region", key="West Coast (Westpower)"),
        label="NZ Region: West Coast",
        short_label="NZ: West Coast",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "total", key="NYCA"),
        label="NYISO Grid Total (NYCA)",
        short_label="NYISO Total",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "zone", key="N.Y.C."),
        label="NYISO Zone: New York City",
        short_label="NYISO: NYC",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "zone", key="LONGIL"),
        label="NYISO Zone: Long Island",
        short_label="NYISO: Long Island",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "zone", key="WEST"),
        label="NYISO Zone: West",
        short_label="NYISO: West",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "zone", key="NORTH"),
        label="NYISO Zone: North",
        short_label="NYISO: North",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nyiso", "zone", key="CAPITL"),
        label="NYISO Zone: Capital",
        short_label="NYISO: Capital",
        normalize_by_active_entities=False,
        promotion_role=PromotionRole.WARMUP,
    ),
)
_TARGETS_BY_ID: Final[dict[str, CanonicalSeriesTarget]] = {t.series_id: t for t in CANONICAL_BENCHMARK_TARGETS}


def canonical_target_by_id(series_id: str) -> CanonicalSeriesTarget | None:
    if not isinstance(series_id, str):
        raise ValueError(f"series_id must be str, got {type(series_id).__name__}")
    return _TARGETS_BY_ID.get(series_id)


def is_pacific_weekend(ts_utc: int) -> bool:
    epoch = validate_5m_timestamp(ts_utc)
    dt_pt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE)
    return dt_pt.weekday() in _PACIFIC_WEEKEND_WEEKDAYS


def require_pacific_weekend(ts_utc: int, field_name: str = "effective_from_utc") -> int:
    epoch = validate_5m_timestamp(ts_utc)
    if not is_pacific_weekend(epoch):
        raise ScheduleRuleError(
            f"{field_name} ({format_pacific_iso(epoch)}) must fall on Saturday or Sunday in {CANONICAL_TIMEZONE}"
        )
    return epoch


def previous_pacific_saturday_utc(ts_utc: int) -> int:
    epoch = require_non_neg_int(ts_utc, "ts_utc")
    dt_pt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE)
    days_since_saturday = (dt_pt.weekday() - 5) % 7
    sat_date = dt_pt.date() - timedelta(days=days_since_saturday)
    sat_midnight_pt = datetime(sat_date.year, sat_date.month, sat_date.day, 0, 0, 0, tzinfo=PACIFIC_ZONE)
    sat_utc = int(sat_midnight_pt.astimezone(timezone.utc).timestamp())
    return validate_5m_timestamp(sat_utc)


def format_pacific_iso(ts_utc: int) -> str:
    epoch = require_non_neg_int(ts_utc, "ts_utc")
    return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE).isoformat()
