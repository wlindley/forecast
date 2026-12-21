from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from datetime import date, datetime, timezone

from forecast_common.testing import FakeClock
from forecast_data.analytics import AnalyticsService, SeriesQuery
from forecast_data.granularity_snapshot import build_granularity_snapshot
from forecast_data.ingest import IngestService
from forecast_data.models import to_epoch_utc
from forecast_data.sources.base import PollContext, ReconcileUnit
from forecast_data.sources.ercot import ERCOT_SPEC, ErcotSource, ercot_catalog
from forecast_data.sources.ercot_client import DEFAULT_TOKEN_URL, ErcotClient
from forecast_data.sources.ercot_common import (
    ERCOT_DEMAND_ENTITY_ID,
    ERCOT_ESR_ENTITY_ID,
    ErcotAuthError,
    ErcotCredentials,
    ErcotNotConfiguredError,
)
from forecast_data.state import StateDb
from forecast_data.storage.duckdb_store import DuckDbParquetStore
from forecast_data.tests.fakes import FakeHttpClient

_CREDS = ErcotCredentials("u@example.com", "pw", "subkey")
_FIELDS = [{"name": n} for n in ("AGCExecTime", "DSTFlag", "AGCExecTimeUTC", "SystemDemand", "ESRChargingMW")]


def _payload(rows: list[list[object]]) -> bytes:
    return json.dumps({
        "_meta": {"totalRecords": len(rows), "pageSize": 100000, "totalPages": 1 if rows else 0, "currentPage": 1},
        "fields": _FIELDS,
        "data": rows,
    }).encode("utf-8")


def _client(rows: list[list[object]]) -> tuple[ErcotClient, FakeHttpClient]:
    body = _payload(rows)
    http = FakeHttpClient(
        handler=lambda _u, _h: body,
        post_routes={DEFAULT_TOKEN_URL: json.dumps({"id_token": "tok", "expires_in": "3600"}).encode("utf-8")},
    )
    return ErcotClient(http, _CREDS, min_request_interval_s=0.0), http


class ErcotSourceTest(unittest.TestCase):
    def test_catalog_excludes_esr_from_total_and_config_states(self) -> None:
        cat = ercot_catalog()
        self.assertEqual({e.entity_id for e in cat.entities}, {ERCOT_DEMAND_ENTITY_ID, ERCOT_ESR_ENTITY_ID})
        total_ids = {h.entity_id for h in cat.hierarchy if h.level == "total"}
        self.assertEqual(total_ids, {ERCOT_DEMAND_ENTITY_ID})
        comp_keys = {(h.entity_id, h.group_key) for h in cat.hierarchy if h.level == "component"}
        self.assertEqual(comp_keys, {(ERCOT_DEMAND_ENTITY_ID, "System Demand"), (ERCOT_ESR_ENTITY_ID, "ESR Charging")})

        unconf = ErcotSource(None)
        self.assertFalse(unconf.is_live_configured)
        self.assertFalse(unconf.is_reconcile_configured)
        with self.assertRaises(ErcotNotConfiguredError):
            unconf.fetch_live(PollContext(now_utc=1750000200))

        partial = ErcotSource(None, missing_env_vars=("ERCOT_API_PASSWORD",))
        self.assertTrue(partial.is_live_configured)
        self.assertTrue(partial.is_reconcile_configured)
        with self.assertRaises(ErcotAuthError) as err:
            partial.fetch_live(PollContext(now_utc=1750000200))
        self.assertIn("ERCOT_API_PASSWORD", str(err.exception))

    def test_live_settle_delay_cursor_and_empty_reconcile(self) -> None:
        client, http = _client([
            ["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 45.0, -2.5],
            ["2025-06-01T07:05:04", False, "2025-06-01T12:05:04Z", 99.0, 99.0],
        ])
        src = ErcotSource(client, settle_delay_seconds=30)
        now_settling = to_epoch_utc(datetime(2025, 6, 1, 12, 5, 10, tzinfo=timezone.utc))
        self.assertEqual(src.fetch_live(PollContext(now_utc=now_settling, lookback_minutes=30)).batch.observations, ())
        now_settled = to_epoch_utc(datetime(2025, 6, 1, 12, 5, 35, tzinfo=timezone.utc))
        poll = src.fetch_live(PollContext(now_utc=now_settled, lookback_minutes=30))
        t_slot = to_epoch_utc(datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc))
        self.assertEqual({o.timestamp_utc for o in poll.batch.observations}, {t_slot})
        self.assertEqual(poll.new_cursor, str(t_slot))
        self.assertIn("AGCExecTimeFrom=2025-06-01T06%3A35%3A00", http.calls[-1].url)

        empty_client, _ = _client([])
        empty_src = ErcotSource(empty_client)
        self.assertIsNone(empty_src.fetch_live(PollContext(now_utc=now_settled)).new_cursor)
        unit = ReconcileUnit("2025-06-01", date(2025, 6, 1), t_slot, t_slot + 300)
        self.assertIsNone(empty_src.fetch_reconcile_unit(unit))
        rec_units = empty_src.plan_reconcile(datetime(2025, 5, 31, 12, 0, tzinfo=timezone.utc), days_back=5)
        self.assertEqual([u.trading_date for u in rec_units], [date(2025, 5, 29), date(2025, 5, 30)])

    def test_per_entity_hygiene_bounds(self) -> None:
        hygiene = ERCOT_SPEC.hygiene
        self.assertTrue(hygiene.is_valid_load(45_000_000.0, entity_id=ERCOT_DEMAND_ENTITY_ID))
        self.assertFalse(hygiene.is_valid_load(-1.0, entity_id=ERCOT_DEMAND_ENTITY_ID))
        self.assertFalse(hygiene.is_valid_load(160_000_000.0, entity_id=ERCOT_DEMAND_ENTITY_ID))
        self.assertTrue(hygiene.is_valid_load(-10_000_000.0, entity_id=ERCOT_ESR_ENTITY_ID))
        self.assertFalse(hygiene.is_valid_load(60_000_000.0, entity_id=ERCOT_ESR_ENTITY_ID))

    def test_end_to_end_ingest_analytics_and_granularity(self) -> None:
        rows: list[list[object]] = [
            ["2025-06-01T07:00:04", False, "2025-06-01T12:00:04Z", 45.0, -3.0],
            ["2025-06-01T07:05:04", False, "2025-06-01T12:05:04Z", 46.0, 2.0],
        ]
        client, _ = _client(rows)
        src = ErcotSource(client)
        clock = FakeClock(datetime(2025, 6, 2, 12, 0, tzinfo=timezone.utc))
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = pathlib.Path(tmp)
            store = DuckDbParquetStore(data_dir)
            with StateDb(store.state_db_path) as state:
                svc = IngestService(state, store, clock, {"ercot": src})
                bf = svc.backfill("ercot", date(2025, 6, 1), date(2025, 6, 1))
                self.assertEqual((bf.succeeded_items, bf.failed_items), (1, 0))
            analytics = AnalyticsService(store, clock, (ERCOT_SPEC,))
            t0 = to_epoch_utc(datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc))
            tot = analytics.get_series(SeriesQuery("ercot", t0, t0 + 600, level="total"))
            comp = analytics.get_series(SeriesQuery("ercot", t0, t0 + 600, level="component", keys=("ESR Charging",)))
            self.assertEqual((tot.series[0].key, tot.series[0].points[0].load_kw), ("ERCOT", 45_000.0))
            self.assertEqual((comp.series[0].key, comp.series[0].points[0].load_kw), ("ESR Charging", -3_000.0))
            snap = build_granularity_snapshot(analytics, clock)
            self.assertEqual(snap["status"], "ok")


if __name__ == "__main__":
    unittest.main()
