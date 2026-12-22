from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Final

import requests

from forecast_data.boundaries.http import HttpClient
from forecast_data.models import Observation, Quality
from forecast_data.sources.nyiso_common import NYISO_TZ, NyisoBatch, parse_pal_csv

DEFAULT_OASIS_BASE_URL: Final[str] = "https://oasis-postings.prod.nysdi.com/RT_ACTUAL_LOAD/CSV"


def pal_csv_url(trading_date: date, base_url: str = DEFAULT_OASIS_BASE_URL) -> str:
    return f"{base_url.rstrip('/')}/{trading_date:%Y/%m/%d}/pal-{trading_date:%Y%m%d}.csv"


def nyiso_dates_for_window(start_utc: int, end_utc: int) -> tuple[date, ...]:
    if start_utc >= end_utc:
        return ()
    start_day = datetime.fromtimestamp(start_utc, tz=timezone.utc).astimezone(NYISO_TZ).date()
    end_day = datetime.fromtimestamp(end_utc - 1, tz=timezone.utc).astimezone(NYISO_TZ).date()
    span = (end_day - start_day).days + 1
    return tuple(start_day + timedelta(days=i) for i in range(span))


def _is_not_found(exc: requests.HTTPError) -> bool:
    return exc.response is not None and exc.response.status_code == 404


class NyisoClient:

    def __init__(
        self,
        http: HttpClient,
        *,
        base_url: str = DEFAULT_OASIS_BASE_URL,
        timeout_s: float = 30.0,
    ) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def fetch_day(
        self,
        trading_date: date,
        *,
        quality: Quality,
        include_entities: frozenset[str] | None = None,
        start_utc: int | None = None,
        end_utc: int | None = None,
        fill_missing_grid: bool = True,
    ) -> NyisoBatch:
        url = pal_csv_url(trading_date, self._base_url)
        raw_text = self._http.get(url, timeout_s=self._timeout_s).decode("utf-8-sig")
        return parse_pal_csv(
            raw_text,
            trading_date=trading_date,
            quality=quality,
            include_entities=include_entities,
            start_utc=start_utc,
            end_utc=end_utc,
            fill_missing_grid=fill_missing_grid,
        )

    def fetch_live_window(
        self,
        start_utc: int,
        end_utc: int,
        *,
        include_entities: frozenset[str] | None = None,
    ) -> NyisoBatch:
        days = nyiso_dates_for_window(start_utc, end_utc)
        if not days:
            return NyisoBatch(())
        latest_day = days[-1]
        merged: dict[tuple[int, str], Observation] = {}
        for day in days:
            try:
                batch = self.fetch_day(
                    day,
                    quality=Quality.LIVE,
                    include_entities=include_entities,
                    start_utc=start_utc,
                    end_utc=end_utc,
                    fill_missing_grid=False,
                )
            except requests.HTTPError as exc:
                if day == latest_day and _is_not_found(exc):
                    continue
                raise
            for obs in batch.observations:
                merged[(obs.timestamp_utc, obs.entity_id)] = obs
        return NyisoBatch(tuple(merged[key] for key in sorted(merged)))
