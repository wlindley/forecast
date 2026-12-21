from __future__ import annotations

import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

import requests

from forecast_common import build_trace_filename
from forecast_common.testing import FakeClock
from forecast_data.analytics import AnalyticsService, SeriesQuery
from forecast_data.models import Observation, Quality, to_epoch_utc
from forecast_data.sources.base import PollContext
from forecast_data.sources.nyiso import NYISO_SPEC, NyisoSource, nyiso_catalog
from forecast_data.sources.nyiso_client import NyisoClient, pal_csv_url
from forecast_data.sources.nyiso_common import NYISO_SOURCE_ID, NYISO_TOTAL_KEY, NYISO_ZONES
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeHttpClient, make_http_error
from forecast_data.web.app import _parse_keys

T0 = to_epoch_utc(datetime(2025, 1, 15, 5, 0, tzinfo=timezone.utc))
HEADER = '"Time Stamp","Time Zone","Name","PTID","Load"\n'


def _day_csv(day: date) -> bytes:
    rows = [
        f'"{day:%m/%d/%Y} 00:00:00","EST","{z.name}",{z.ptid},100.0\n'
        for z in NYISO_ZONES
    ]
    return (HEADER + "".join(rows)).encode("utf-8")


def _raise_404(url: str, _hdrs: object) -> bytes:
    raise make_http_error(404, url)


def _raise_500(url: str, _hdrs: object) -> bytes:
    raise make_http_error(500, url)


class NyisoSourceTest(unittest.TestCase):
    def test_catalog_and_hygiene_bounds(self) -> None:
        cat = nyiso_catalog()
        self.assertEqual(len(cat.entities), 11)
        self.assertEqual(len(cat.hierarchy), 22)
        nyc = {e.entity_id: e for e in cat.entities}["N.Y.C."]
        self.assertEqual(nyc.metadata_dict["ptid"], "61761")
        self.assertTrue(NYISO_SPEC.allow_public_entity_ids)
        self.assertEqual(NYISO_SPEC.default_workers, 4)
        self.assertTrue(NYISO_SPEC.hygiene.is_valid_load(-1_000_000.0))
        self.assertTrue(NYISO_SPEC.hygiene.is_valid_load(15_000_000.0))
        self.assertFalse(NYISO_SPEC.hygiene.is_valid_load(-3_000_000.0))
        self.assertFalse(NYISO_SPEC.hygiene.is_valid_load(30_000_000.0))
        self.assertEqual(len(NYISO_SPEC.hygiene.guards_for_level("total")), 1)
        self.assertEqual(len(NYISO_SPEC.hygiene.guards_for_level("zone")), 0)

    def test_backfill_live_and_reconcile_contracts(self) -> None:
        d0, d1 = date(2025, 1, 14), date(2025, 1, 15)
        http = FakeHttpClient(routes={
            pal_csv_url(d0): _day_csv(d0),
            pal_csv_url(d1): _day_csv(d1),
        })
        src = NyisoSource(NyisoClient(http))
        plan = src.plan_backfill(d1, d1)
        self.assertEqual(len(plan.units), 1)
        batch = src.fetch_backfill_unit(plan.units[0])
        self.assertEqual(len(batch.observations), 288 * 11)

        poll = src.fetch_live(PollContext(now_utc=T0 + 300, lookback_minutes=30))
        self.assertEqual(len(poll.batch.observations), 11)
        self.assertEqual(poll.new_cursor, str(T0))
        self.assertEqual(len(poll.batch.entities), 11)

        empty_src = NyisoSource(NyisoClient(FakeHttpClient(handler=_raise_404)))
        units = empty_src.plan_reconcile(datetime(2025, 1, 16, 12, 0, tzinfo=timezone.utc), days_back=1)
        self.assertEqual(len(units), 1)
        self.assertIsNone(empty_src.fetch_reconcile_unit(units[0]))

        err_src = NyisoSource(NyisoClient(FakeHttpClient(handler=_raise_500)))
        with self.assertRaises(requests.HTTPError):
            err_src.fetch_reconcile_unit(units[0])

    def test_trailing_coverage_guard_masks_single_zone_dropout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DuckDbParquetStore(pathlib.Path(tmp) / "data")
            cat = nyiso_catalog()
            with StateDb(store.state_db_path) as db:
                db.upsert_entities(cat.entities)
                db.replace_entity_hierarchy(NYISO_SOURCE_ID, cat.hierarchy)
            obs = [
                Observation(T0, NYISO_SOURCE_ID, z.name, 100_000.0, False, Quality.RECONCILED)
                for z in NYISO_ZONES
            ]
            obs.extend(
                Observation(T0 + 300, NYISO_SOURCE_ID, z.name, 100_000.0, False, Quality.RECONCILED)
                for z in NYISO_ZONES if z.name != "N.Y.C."
            )
            store.write_observations(obs)
            analytics = AnalyticsService(store, FakeClock(datetime(2025, 1, 15, 6, 0, tzinfo=timezone.utc)), (NYISO_SPEC,))
            total_res = analytics.get_series(
                SeriesQuery(NYISO_SOURCE_ID, T0, T0 + 600, level="total", keys=(NYISO_TOTAL_KEY,), resolution="5m")
            )
            pts = {p.timestamp_utc: p.load_kw for p in total_res.series[0].points}
            self.assertEqual(pts[T0], 1_100_000.0)
            self.assertIsNone(pts.get(T0 + 300))
            zone_res = analytics.get_series(
                SeriesQuery(NYISO_SOURCE_ID, T0, T0 + 600, level="zone", keys=("WEST",), resolution="5m")
            )
            zone_pts = {p.timestamp_utc: p.load_kw for p in zone_res.series[0].points}
            self.assertEqual(zone_pts[T0 + 300], 100_000.0)

    def test_special_char_zone_keys_round_trip(self) -> None:
        for sid in ("nyiso/total/NYCA", "nyiso/zone/N.Y.C.", "nyiso/zone/HUD VL"):
            fname = build_trace_filename("models_1h", sid, "persistence")
            self.assertTrue(fname.endswith(".json"))
        self.assertEqual(_parse_keys({"keys": ["N.Y.C.,HUD VL"]}), ("N.Y.C.", "HUD VL"))
