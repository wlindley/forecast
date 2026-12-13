"""NZ EMI historical 5-minute RTD dispatch CSV and NSP hierarchy client/parsers.

User docs:
    Use `NzEmiHistoricalClient(http)` to download daily RTD dispatch CSVs
    (`fetch_dispatch_day`) and effective-dated `NetworkSupplyPointsTable` rows
    (`fetch_nsp_table`). Pure helpers (`parse_dispatch_csv`, `parse_nsp_csv`,
    `nz_trading_day_grid_utc`, `dispatch_csv_url`, `find_latest_nsp_url`) run
    without HTTP I/O.

Maintainer docs:
    Depends only on `forecast_data.models`, `forecast_data.boundaries.http`,
    and `forecast_data.sources.nz_emi_common`. Multi-unit POC summing and
    missing-slot materialization are delegated to `NzRtdAccumulator` on the
    exact `Pacific/Auckland` 5m UTC grid (288/276/300 slots). `parse_dispatch_csv`
    uses indexed `csv.reader` and caches `IntervalDateTime -> epoch_utc` per
    file (~288 unique timestamps across ~80k rows/day) to minimize CPU cost.
    `parse_nsp_csv` validates required headers upfront, maps blank `Island`
    cells to `Island.UNKNOWN`, and skips isolated malformed rows up to
    `max(5, 5%)` while failing loudly on broad schema breaks.
"""
from __future__ import annotations

import csv
import io
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import Quality, to_epoch_utc, utc_grid_5m, validate_5m_timestamp
from forecast_data.sources.nz_emi_common import (
    NZ_TZ, Island, NzDispatchBatch, NzHierarchyRow, NzRtdAccumulator,
    ReconciliationType, decode_utf8_text,
)

EARLIEST_DISPATCH_DATE = date(2020, 9, 10)
DEFAULT_DISPATCH_BASE_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/NodalPricesAndVolumes"
)
DEFAULT_NSP_DIR_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/MappingsAndGeospatial/NetworkSupplyPointsTable"
)
_NSP_FILENAME_RE = re.compile(r"(\d{8}_NetworkSupplyPointsTable\.csv)")
_LOGGER = logging.getLogger(__name__)
_REQUIRED_NSP_COLUMNS = (
    "POC code",
    "Network participant",
    "Island",
    "Reconciliation type",
    "Start date",
    "Network reporting region",
)
# Allow isolated upstream row corruption (e.g. a single column-shifted row) while
# still failing loudly if the NSP table schema breaks broadly.
_NSP_MAX_SKIP_FLOOR = 5
_NSP_MAX_SKIP_FRACTION = 0.05


def nz_trading_day_grid_utc(trading_date: date) -> tuple[int, ...]:
    """Return the exact half-open 5m UTC slot grid for one NZ trading day."""
    next_day = trading_date + timedelta(days=1)
    start_nz = datetime(trading_date.year, trading_date.month, trading_date.day, tzinfo=NZ_TZ)
    end_nz = datetime(next_day.year, next_day.month, next_day.day, tzinfo=NZ_TZ)
    return utc_grid_5m(to_epoch_utc(start_nz), to_epoch_utc(end_nz))


def dispatch_csv_url(trading_date: date, base_url: str = DEFAULT_DISPATCH_BASE_URL) -> str:
    """Build the unauthenticated NZ EMI daily RTD dispatch CSV URL."""
    base = base_url.rstrip("/")
    return f"{base}/{trading_date:%Y}/{trading_date:%Y%m%d}_DispatchNodalPricesAndVolumes.csv"


@dataclass(frozen=True, slots=True)
class _DispatchCols:
    case_type: int
    interval_dt: int
    poc: int
    load_mw: int
    gen_mw: int
    price: int
    is_dead: int
    is_disconnected: int
    trading_date: int


def _resolve_dispatch_cols(header: list[str]) -> _DispatchCols:
    idx = {col: i for i, col in enumerate(header)}
    return _DispatchCols(
        case_type=idx.get("CaseTypeCode", -1),
        interval_dt=idx.get("IntervalDateTime", -1),
        poc=idx.get("PointOfConnectionCode", -1),
        load_mw=idx.get("LoadMegawatts", -1),
        gen_mw=idx.get("GenerationMegawatts", -1),
        price=idx.get("DollarsPerMegawattHour", -1),
        is_dead=idx.get("IsDeadFlag", -1),
        is_disconnected=idx.get("IsDisconnectedFlag", -1),
        trading_date=idx.get("TradingDate", -1),
    )


def _csv_float(row: list[str], idx: int) -> float | None:
    if idx < 0 or idx >= len(row):
        return None
    raw = row[idx]
    if not raw:
        return None
    stripped = raw.strip()
    return float(stripped) if stripped else None


def _csv_flag_y(row: list[str], idx: int) -> bool:
    if idx < 0 or idx >= len(row):
        return False
    raw = row[idx]
    return raw == "Y" or (raw != "N" and raw.strip().upper() == "Y")


def _parse_cached_ts(raw_ts: str, cache: dict[str, int]) -> int:
    ts = cache.get(raw_ts)
    if ts is None:
        ts = validate_5m_timestamp(to_epoch_utc(datetime.fromisoformat(raw_ts.strip())))
        cache[raw_ts] = ts
    return ts


def _accumulate_rtd_row(
    acc: NzRtdAccumulator, row: list[str], cols: _DispatchCols, ts_cache: dict[str, int], need_date: bool
) -> date | None:
    if cols.interval_dt < 0 or cols.interval_dt >= len(row):
        raise KeyError("IntervalDateTime")
    if cols.poc < 0 or cols.poc >= len(row):
        raise KeyError("PointOfConnectionCode")
    acc.add(
        _parse_cached_ts(row[cols.interval_dt], ts_cache),
        row[cols.poc],
        load_mw=_csv_float(row, cols.load_mw),
        gen_mw=_csv_float(row, cols.gen_mw),
        price=_csv_float(row, cols.price),
        is_dead=_csv_flag_y(row, cols.is_dead),
        is_disconnected=_csv_flag_y(row, cols.is_disconnected),
    )
    if not need_date or cols.trading_date < 0 or cols.trading_date >= len(row):
        return None
    raw_td = row[cols.trading_date].strip()
    return date.fromisoformat(raw_td) if raw_td else None


def parse_dispatch_csv(raw_csv: str | bytes, *, trading_date: date | None = None) -> NzDispatchBatch:
    """Parse an NZ EMI daily `DispatchNodalPricesAndVolumes` CSV into canonical rows."""
    reader = csv.reader(io.StringIO(decode_utf8_text(raw_csv)))
    header = next(reader, None)
    if not header:
        return NzDispatchBatch((), (), trading_date=trading_date)
    cols = _resolve_dispatch_cols(header)
    if cols.case_type < 0:
        return NzDispatchBatch((), (), trading_date=trading_date)
    acc = NzRtdAccumulator()
    ts_cache: dict[str, int] = {}
    inferred_date = trading_date
    case_idx = cols.case_type
    for row in reader:
        if case_idx >= len(row):
            continue
        case_val = row[case_idx]
        if case_val != "RTD" and case_val.strip().upper() != "RTD":
            continue
        row_date = _accumulate_rtd_row(acc, row, cols, ts_cache, inferred_date is None)
        if inferred_date is None and row_date is not None:
            inferred_date = row_date
    expected = nz_trading_day_grid_utc(inferred_date) if inferred_date is not None else ()
    return acc.build(Quality.RECONCILED, expected_timestamps=expected, trading_date=inferred_date)


def _nsp_cell(row: Mapping[str | None, object], column: str) -> str:
    val = row.get(column)
    return val.strip() if isinstance(val, str) else ""


def _is_non_empty_csv_row(row: Mapping[str | None, object]) -> bool:
    for val in row.values():
        items = val if isinstance(val, list) else (val,)
        if any(isinstance(item, str) and item.strip() for item in items):
            return True
    return False


def _validate_nsp_headers(fieldnames: Sequence[str] | None) -> None:
    present = set(fieldnames or ())
    missing = [col for col in _REQUIRED_NSP_COLUMNS if col not in present]
    if missing:
        raise ValueError(f"NZ EMI NSP CSV missing required columns: {', '.join(missing)}")


def _parse_nsp_row(row: Mapping[str | None, object]) -> NzHierarchyRow:
    # Newly registered NSPs can omit "Network reporting region" or "Island"; fall back to Zone/Unknown.
    region = _nsp_cell(row, "Network reporting region") or _nsp_cell(row, "Zone") or "Unknown"
    island_raw = _nsp_cell(row, "Island")
    island = Island(island_raw) if island_raw else Island.UNKNOWN
    end_raw = _nsp_cell(row, "End date")
    embedded_raw = _nsp_cell(row, "Embedded under POC code")
    return NzHierarchyRow(
        poc=_nsp_cell(row, "POC code"),
        network=_nsp_cell(row, "Network participant"),
        island=island,
        region=region,
        reconciliation_type=ReconciliationType(_nsp_cell(row, "Reconciliation type")),
        start_date=date.fromisoformat(_nsp_cell(row, "Start date")),
        end_date=date.fromisoformat(end_raw) if end_raw else None,
        embedded_under_poc=embedded_raw or None,
    )


def parse_nsp_csv(raw_csv: str | bytes) -> tuple[NzHierarchyRow, ...]:
    """Parse an NZ EMI `NetworkSupplyPointsTable` CSV into effective-dated rows."""
    reader = csv.DictReader(io.StringIO(decode_utf8_text(raw_csv)))
    _validate_nsp_headers(reader.fieldnames)
    rows: list[NzHierarchyRow] = []
    non_empty = skipped = 0
    for line_no, raw_row in enumerate(reader, start=2):
        if not _is_non_empty_csv_row(raw_row):
            continue
        non_empty += 1
        try:
            rows.append(_parse_nsp_row(raw_row))
        except ValueError as exc:
            skipped += 1
            _LOGGER.warning("Skipping malformed NZ EMI NSP row at line %d: %s", line_no, exc)
    max_skipped = max(_NSP_MAX_SKIP_FLOOR, non_empty * _NSP_MAX_SKIP_FRACTION)
    if non_empty > 0 and (not rows or skipped > max_skipped):
        raise ValueError(f"NZ EMI NSP CSV rejected: {skipped}/{non_empty} non-empty rows failed validation")
    return tuple(rows)


def find_latest_nsp_url(directory_html: str | bytes, base_url: str = DEFAULT_NSP_DIR_URL) -> str:
    """Extract the newest `YYYYMMDD_NetworkSupplyPointsTable.csv` link from directory HTML."""
    matches = _NSP_FILENAME_RE.findall(decode_utf8_text(directory_html))
    if not matches:
        raise ValueError("No NetworkSupplyPointsTable CSV links found in directory listing")
    return f"{base_url.rstrip('/')}/{max(matches)}"


class NzEmiHistoricalClient:
    """HTTP client for unauthenticated NZ EMI daily RTD CSVs and NSP hierarchy tables."""

    def __init__(
        self,
        http: HttpClient,
        *,
        dispatch_base_url: str = DEFAULT_DISPATCH_BASE_URL,
        nsp_dir_url: str = DEFAULT_NSP_DIR_URL,
        timeout_s: float = 60.0,
    ) -> None:
        self._http = http
        self._dispatch_base_url = dispatch_base_url
        self._nsp_dir_url = nsp_dir_url
        self._timeout_s = timeout_s

    def fetch_dispatch_day(self, trading_date: date) -> NzDispatchBatch:
        raw = self._http.get(dispatch_csv_url(trading_date, self._dispatch_base_url), timeout_s=self._timeout_s)
        return parse_dispatch_csv(raw, trading_date=trading_date)

    def fetch_nsp_table(self, as_of: date | None = None) -> tuple[NzHierarchyRow, ...]:
        if as_of is not None:
            url = f"{self._nsp_dir_url.rstrip('/')}/{as_of:%Y%m%d}_NetworkSupplyPointsTable.csv"
        else:
            url = find_latest_nsp_url(self._http.get(self._nsp_dir_url, timeout_s=self._timeout_s), self._nsp_dir_url)
        return parse_nsp_csv(self._http.get(url, timeout_s=self._timeout_s))
