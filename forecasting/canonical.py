"""Canonical benchmark target definitions and Pacific weekend schedule helpers.

User docs:
    Import `CANONICAL_TIMEZONE`, `CANONICAL_HORIZON_SECONDS`,
    `CANONICAL_TARGET_QUANTILE`, `CANONICAL_BENCHMARK_TARGETS`,
    `CanonicalSeriesTarget`, `ScheduleRuleError`, and Pacific time helpers
    (`is_pacific_weekend`, `require_pacific_weekend`,
    `previous_pacific_saturday_utc`, `format_pacific_iso`) from `forecasting`
    or `forecasting.canonical`.

Maintainer docs:
    Leaf policy module in `forecasting` depending only on stdlib (`zoneinfo`,
    `datetime`), `forecast_common.validation`, `forecast_data`, and
    `forecasting.models`. All persisted timestamps stay in aligned 5-minute UTC
    epoch seconds while weekend transition rules and display formatting convert
    unambiguously through `ZoneInfo("America/Los_Angeles")`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final
from zoneinfo import ZoneInfo

from forecast_common.validation import require_non_empty_str, require_non_neg_int
from forecast_data import validate_5m_timestamp
from forecasting.models import SeriesRef

CANONICAL_TIMEZONE: Final[str] = "America/Los_Angeles"
CANONICAL_HORIZON_SECONDS: Final[int] = 3600
CANONICAL_TARGET_QUANTILE: Final[float] = 0.999
PACIFIC_ZONE: Final[ZoneInfo] = ZoneInfo(CANONICAL_TIMEZONE)
_PACIFIC_WEEKEND_WEEKDAYS: Final[frozenset[int]] = frozenset({5, 6})


class ScheduleRuleError(ValueError):
    """Raised when a schedule transition violates Pacific Sat/Sun or append-only rules."""


@dataclass(frozen=True)
class CanonicalSeriesTarget:
    """One canonical benchmark target series paired with human-readable labels."""

    series: SeriesRef
    label: str
    short_label: str

    def __post_init__(self) -> None:
        if not isinstance(self.series, SeriesRef):
            raise ValueError(f"series must be SeriesRef, got {self.series!r}")
        require_non_empty_str(self.label, "label", trimmed=True)
        require_non_empty_str(self.short_label, "short_label", trimmed=True)

    @property
    def series_id(self) -> str:
        return self.series.canonical_id


CANONICAL_BENCHMARK_TARGETS: Final[tuple[CanonicalSeriesTarget, ...]] = (
    CanonicalSeriesTarget(
        series=SeriesRef("heatpump", "fleet_total"),
        label="Heatpump Fleet Total",
        short_label="Heatpump Fleet",
    ),
    CanonicalSeriesTarget(
        series=SeriesRef("nz_emi", "total", key="NZ"),
        label="NZ National Grid Total",
        short_label="NZ Grid Total",
    ),
)


def is_pacific_weekend(ts_utc: int) -> bool:
    """Return True iff aligned 5-minute `ts_utc` falls on Saturday or Sunday in Pacific time."""
    epoch = validate_5m_timestamp(ts_utc)
    dt_pt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE)
    return dt_pt.weekday() in _PACIFIC_WEEKEND_WEEKDAYS


def require_pacific_weekend(ts_utc: int, field_name: str = "effective_from_utc") -> int:
    """Validate aligned 5-minute `ts_utc` and require Saturday or Sunday in Pacific time."""
    epoch = validate_5m_timestamp(ts_utc)
    if not is_pacific_weekend(epoch):
        raise ScheduleRuleError(
            f"{field_name} ({format_pacific_iso(epoch)}) must fall on Saturday or Sunday in {CANONICAL_TIMEZONE}"
        )
    return epoch


def previous_pacific_saturday_utc(ts_utc: int) -> int:
    """Return `00:00 America/Los_Angeles` on the most recent Saturday `<= ts_utc` as UTC epoch."""
    epoch = require_non_neg_int(ts_utc, "ts_utc")
    dt_pt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE)
    days_since_saturday = (dt_pt.weekday() - 5) % 7
    sat_date = dt_pt.date() - timedelta(days=days_since_saturday)
    # Midnight on Pacific Saturday never crosses US Sunday DST transitions (always 07:00 or 08:00 UTC).
    sat_midnight_pt = datetime(sat_date.year, sat_date.month, sat_date.day, 0, 0, 0, tzinfo=PACIFIC_ZONE)
    sat_utc = int(sat_midnight_pt.astimezone(timezone.utc).timestamp())
    return validate_5m_timestamp(sat_utc)


def format_pacific_iso(ts_utc: int) -> str:
    """Format a non-negative UTC epoch timestamp as an ISO 8601 string in `America/Los_Angeles`."""
    epoch = require_non_neg_int(ts_utc, "ts_utc")
    return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(PACIFIC_ZONE).isoformat()
