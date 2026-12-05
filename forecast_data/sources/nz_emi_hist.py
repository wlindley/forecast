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
    exact `Pacific/Auckland` 5m UTC grid (288/276/300 slots).
"""
from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime, timedelta

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import (
    Island, NzHierarchyRow, Quality, ReconciliationType, to_epoch_utc,
    utc_grid_5m,
)
from forecast_data.sources.nz_emi_common import (
    NZ_TZ, NzDispatchBatch, NzRtdAccumulator, decode_utf8_text,
    parse_optional_float,
)

EARLIEST_DISPATCH_DATE = date(2020, 9, 10)
DEFAULT_DISPATCH_BASE_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/NodalPricesAndVolumes"
)
DEFAULT_NSP_DIR_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/MappingsAndGeospatial/NetworkSupplyPointsTable"
)
_NSP_FILENAME_RE = re.compile(r"(\d{8}_NetworkSupplyPointsTable\.csv)")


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


def _accumulate_rtd_row(acc: NzRtdAccumulator, row: dict[str, str]) -> date | None:
    ts = to_epoch_utc(datetime.fromisoformat(row["IntervalDateTime"].strip()))
    acc.add(
        ts,
        row["PointOfConnectionCode"],
        load_mw=parse_optional_float(row.get("LoadMegawatts")),
        gen_mw=parse_optional_float(row.get("GenerationMegawatts")),
        price=parse_optional_float(row.get("DollarsPerMegawattHour")),
        is_dead=row.get("IsDeadFlag", "").strip().upper() == "Y",
        is_disconnected=row.get("IsDisconnectedFlag", "").strip().upper() == "Y",
    )
    raw_td = row.get("TradingDate", "").strip()
    return date.fromisoformat(raw_td) if raw_td else None


def parse_dispatch_csv(raw_csv: str | bytes, *, trading_date: date | None = None) -> NzDispatchBatch:
    """Parse an NZ EMI daily `DispatchNodalPricesAndVolumes` CSV into canonical rows."""
    reader = csv.DictReader(io.StringIO(decode_utf8_text(raw_csv)))
    acc = NzRtdAccumulator()
    inferred_date = trading_date
    for row in reader:
        if (row.get("CaseTypeCode") or "").strip().upper() != "RTD":
            continue
        row_date = _accumulate_rtd_row(acc, row)
        if inferred_date is None and row_date is not None:
            inferred_date = row_date
    expected = nz_trading_day_grid_utc(inferred_date) if inferred_date is not None else ()
    return acc.build(Quality.RECONCILED, expected_timestamps=expected, trading_date=inferred_date)


def _parse_nsp_row(row: dict[str, str]) -> NzHierarchyRow:
    # Some active NSP entries omit "Network reporting region"; fall back to Zone/Unknown.
    region = row["Network reporting region"].strip() or row.get("Zone", "").strip() or "Unknown"
    end_raw = row.get("End date", "").strip()
    embedded_raw = row.get("Embedded under POC code", "").strip()
    return NzHierarchyRow(
        poc=row["POC code"].strip(),
        network=row["Network participant"].strip(),
        island=Island(row["Island"].strip()),
        region=region,
        reconciliation_type=ReconciliationType(row["Reconciliation type"].strip()),
        start_date=date.fromisoformat(row["Start date"].strip()),
        end_date=date.fromisoformat(end_raw) if end_raw else None,
        embedded_under_poc=embedded_raw or None,
    )


def parse_nsp_csv(raw_csv: str | bytes) -> tuple[NzHierarchyRow, ...]:
    """Parse an NZ EMI `NetworkSupplyPointsTable` CSV into effective-dated rows."""
    reader = csv.DictReader(io.StringIO(decode_utf8_text(raw_csv)))
    return tuple(_parse_nsp_row(r) for r in reader if any((v or "").strip() for v in r.values()))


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
