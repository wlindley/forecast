"""NZ EMI historical 5-minute RTD dispatch CSV and NSP hierarchy client/parsers.

User docs:
    Use `NzEmiHistoricalClient(http)` to download daily RTD dispatch CSVs
    (`fetch_dispatch_day`) and effective-dated `NetworkSupplyPointsTable` rows
    (`fetch_nsp_table`). Pure helpers (`parse_dispatch_csv`, `parse_nsp_csv`,
    `nz_trading_day_grid_utc`, `dispatch_csv_url`, `find_latest_nsp_url`) run
    without HTTP I/O.

Maintainer docs:
    Depends only on `forecast_data.models` and `forecast_data.boundaries.http`.
    Multi-unit POCs (e.g. `ARI1102`) emit separate generator and load rows per
    interval, so values are summed per `(timestamp_utc, poc)` instead of
    last-row-wins. Skipped RTD slots are materialized on the exact
    `Pacific/Auckland` 5m UTC grid (288/276/300 slots) as `is_missing=True`.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import (
    Island, NzCovariate, NzHierarchyRow, Observation, Quality,
    ReconciliationType, Source, mw_to_kw, to_epoch_utc, utc_grid_5m,
    validate_5m_timestamp,
)

NZ_TZ = ZoneInfo("Pacific/Auckland")
EARLIEST_DISPATCH_DATE = date(2020, 9, 10)
DEFAULT_DISPATCH_BASE_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/NodalPricesAndVolumes"
)
DEFAULT_NSP_DIR_URL = (
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/MappingsAndGeospatial/NetworkSupplyPointsTable"
)
_NSP_FILENAME_RE = re.compile(r"(\d{8}_NetworkSupplyPointsTable\.csv)")


@dataclass(frozen=True)
class NzDispatchBatch:
    """Canonical NZ EMI observations and covariates parsed from one dispatch payload."""
    observations: tuple[Observation, ...]
    covariates: tuple[NzCovariate, ...]
    trading_date: date | None = None


@dataclass
class _PocIntervalAccum:
    load_kw: float | None = None
    gen_kw: float | None = None
    price: float | None = None
    is_dead: bool = False
    is_disconnected: bool = False


def _decode_text(raw: str | bytes) -> str:
    return raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw.lstrip("\ufeff")


def _parse_optional_float(raw: str | None) -> float | None:
    stripped = (raw or "").strip()
    return float(stripped) if stripped else None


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


def _accumulate_rtd_row(
    buckets: dict[tuple[int, str], _PocIntervalAccum],
    row: dict[str, str],
) -> tuple[str, date | None]:
    ts = validate_5m_timestamp(to_epoch_utc(datetime.fromisoformat(row["IntervalDateTime"].strip())))
    poc = row["PointOfConnectionCode"].strip()
    acc = buckets.setdefault((ts, poc), _PocIntervalAccum())
    load_mw = _parse_optional_float(row.get("LoadMegawatts"))
    if load_mw is not None:
        acc.load_kw = (acc.load_kw or 0.0) + mw_to_kw(load_mw)
    gen_mw = _parse_optional_float(row.get("GenerationMegawatts"))
    if gen_mw is not None:
        acc.gen_kw = (acc.gen_kw or 0.0) + mw_to_kw(gen_mw)
    if acc.price is None:
        acc.price = _parse_optional_float(row.get("DollarsPerMegawattHour"))
    acc.is_dead = acc.is_dead or row.get("IsDeadFlag", "").strip().upper() == "Y"
    acc.is_disconnected = acc.is_disconnected or row.get("IsDisconnectedFlag", "").strip().upper() == "Y"
    raw_td = row.get("TradingDate", "").strip()
    return poc, (date.fromisoformat(raw_td) if raw_td else None)


def _materialize_dispatch_batch(
    buckets: dict[tuple[int, str], _PocIntervalAccum],
    pocs: set[str],
    trading_date: date | None,
) -> NzDispatchBatch:
    obs: list[Observation] = []
    covs: list[NzCovariate] = []
    for (ts, poc), acc in buckets.items():
        obs.append(Observation(ts, Source.NZ_EMI, poc, acc.load_kw, acc.load_kw is None, Quality.RECONCILED))
        covs.append(NzCovariate(ts, poc, acc.gen_kw, acc.price, acc.is_dead, acc.is_disconnected, Quality.RECONCILED))
    if trading_date is not None and pocs:
        for ts in nz_trading_day_grid_utc(trading_date):
            for poc in pocs:
                if (ts, poc) not in buckets:
                    obs.append(Observation(ts, Source.NZ_EMI, poc, None, True, Quality.RECONCILED))
    obs.sort(key=lambda o: (o.timestamp_utc, o.entity_id))
    covs.sort(key=lambda c: (c.timestamp_utc, c.entity_id))
    return NzDispatchBatch(tuple(obs), tuple(covs), trading_date=trading_date)


def parse_dispatch_csv(raw_csv: str | bytes, *, trading_date: date | None = None) -> NzDispatchBatch:
    """Parse an NZ EMI daily `DispatchNodalPricesAndVolumes` CSV into canonical rows."""
    reader = csv.DictReader(io.StringIO(_decode_text(raw_csv)))
    buckets: dict[tuple[int, str], _PocIntervalAccum] = {}
    pocs: set[str] = set()
    inferred_date = trading_date
    for row in reader:
        if (row.get("CaseTypeCode") or "").strip().upper() != "RTD":
            continue
        poc, row_date = _accumulate_rtd_row(buckets, row)
        pocs.add(poc)
        if inferred_date is None and row_date is not None:
            inferred_date = row_date
    return _materialize_dispatch_batch(buckets, pocs, inferred_date)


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
    reader = csv.DictReader(io.StringIO(_decode_text(raw_csv)))
    return tuple(_parse_nsp_row(r) for r in reader if any((v or "").strip() for v in r.values()))


def find_latest_nsp_url(directory_html: str | bytes, base_url: str = DEFAULT_NSP_DIR_URL) -> str:
    """Extract the newest `YYYYMMDD_NetworkSupplyPointsTable.csv` link from directory HTML."""
    matches = _NSP_FILENAME_RE.findall(_decode_text(directory_html))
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
