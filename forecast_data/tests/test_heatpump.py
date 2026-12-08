import json
import unittest
from collections.abc import Mapping
from datetime import date
from urllib.parse import parse_qs, urlparse

from forecast_data.models import INTERVAL_SECONDS, Quality
from forecast_data.sources.heatpump import (
    HEATPUMP_SOURCE_ID,
    HeatpumpClient,
    HeatpumpSource,
    chunk_utc_range,
    parse_available_feeds,
    parse_catalog,
    parse_timeseries,
)
from forecast_data.tests.fakes import FakeHttpClient


class HeatpumpParserTest(unittest.TestCase):
    def test_chunk_utc_range_aligns_and_splits_30d_half_open(self):
        # Unaligned inputs floor start and ceil end to multiples of 300s.
        base = 1704067200  # 2024-01-01T00:00:00Z
        chunks = chunk_utc_range(base + 123, base + 65 * 86400 + 1, chunk_days=30)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0], (base, base + 30 * 86400))
        self.assertEqual(chunks[1], (base + 30 * 86400, base + 60 * 86400))
        self.assertEqual(chunks[2], (base + 60 * 86400, base + 65 * 86400 + 300))
        self.assertTrue(all(s % INTERVAL_SECONDS == 0 and e % INTERVAL_SECONDS == 0 for s, e in chunks))
        self.assertEqual(chunk_utc_range(base, base), ())
        with self.assertRaises(ValueError):
            chunk_utc_range(base + 300, base)
        with self.assertRaises(ValueError):
            chunk_utc_range(base, base + 300, chunk_days=0)

    def test_parse_catalog_extracts_entities_and_skips_invalid_entries(self):
        raw = json.dumps([
            {
                "id": 1,
                "location": "Selby, Yorkshire",
                "hp_manufacturer": "Mitsubishi",
                "hp_model": "Ecodan",
                "hp_output": 11.2,
                "floor_area": 134,
                "last_updated": 1764892800,
                "latitude": 53.78,
                "longitude": -1.07,
            },
            {"id": 2, "location": "", "hp_model": None, "last_updated": None},
            {"id": None, "location": "Missing ID"},
            {"id": -5, "location": "Negative ID"},
            "not-a-dict",
        ]).encode("utf-8")
        entities = parse_catalog(raw)
        self.assertEqual(len(entities), 2)
        self.assertEqual((entities[0].source, entities[0].entity_id, entities[0].name), (HEATPUMP_SOURCE_ID, "1", "Selby, Yorkshire"))
        self.assertEqual(entities[0].last_seen_utc, 1764892800)
        self.assertEqual(entities[0].metadata_dict["hp_output"], "11.2")
        self.assertEqual(entities[0].metadata_dict["hp_manufacturer"], "Mitsubishi")
        self.assertEqual((entities[1].entity_id, entities[1].name, entities[1].last_seen_utc), ("2", "System 2", None))

    def test_parse_available_feeds_valid_and_invalid_systems(self):
        self.assertIsNone(parse_available_feeds("999999", '{"success":false,"message":"Invalid access"}'))
        self.assertIsNone(parse_available_feeds("99", '{"feeds":{}}'))
        raw = json.dumps({
            "feeds": {
                "heatpump_elec": {"start_time": 1641911700, "end_time": 1795391880, "interval": 10, "unit": "W"},
                "heatpump_heat": {"start_time": 1641911700, "end_time": 1795391880, "interval": 10, "unit": "W"},
                "heatpump_outsideT": {"start_time": 1641911700, "end_time": 1795391880, "unit": "°C"},
                "broken_feed": {"start_time": 2000, "end_time": 1000},
                "extra_unused": {"start_time": 1641911700, "end_time": 1795391880},
            }
        })
        info = parse_available_feeds("1", raw)
        assert info is not None and info.target_feed is not None
        self.assertTrue(info.has_target_feed)
        self.assertEqual(info.target_feed.start_utc, 1641911700)
        self.assertEqual(info.requested_feeds, ("heatpump_elec", "heatpump_heat", "heatpump_outsideT"))

    def test_parse_timeseries_converts_units_handles_nulls_and_drops_inclusive_end(self):
        t0 = 1764892800
        raw = json.dumps({
            # Inclusive end point t0+900 must be dropped for half-open [t0, t0+900).
            "heatpump_elec": [[t0, 1500.0], [t0 + 300, None], [t0 + 900, 9999.0]],
            "immersion_elec": [[t0, 3000.0], [t0 + 300, None]],
            "heatpump_heat": [[t0, 4800.0], [t0 + 600, 0.0]],
            "heatpump_outsideT": [[t0, 6.5], [t0 + 300, 6.0]],
            "heatpump_roomT": {"success": False, "message": "Feed missing"},
        })
        batch = parse_timeseries("1", raw, start_utc=t0, end_utc=t0 + 900, quality=Quality.LIVE)
        self.assertEqual([o.timestamp_utc for o in batch.observations], [t0, t0 + 300, t0 + 600])
        first_kw = batch.observations[0].load_kw
        assert first_kw is not None
        self.assertAlmostEqual(first_kw, 1.5)
        self.assertEqual((batch.observations[0].is_missing, batch.observations[0].quality), (False, Quality.LIVE))
        self.assertTrue(batch.observations[1].is_missing and batch.observations[1].load_kw is None)
        self.assertTrue(batch.observations[2].is_missing and batch.observations[2].load_kw is None)

        cov_map = {(c.timestamp_utc, c.name): c.value for c in batch.covariates}
        self.assertAlmostEqual(cov_map[(t0, "immersion_kw")], 3.0)
        self.assertAlmostEqual(cov_map[(t0, "heat_kw")], 4.8)
        self.assertAlmostEqual(cov_map[(t0, "outside_temp_c")], 6.5)
        self.assertNotIn((t0, "room_temp_c"), cov_map)
        self.assertAlmostEqual(cov_map[(t0 + 300, "outside_temp_c")], 6.0)
        self.assertAlmostEqual(cov_map[(t0 + 600, "heat_kw")], 0.0)
        self.assertEqual(parse_timeseries("1", '{"success":false}', start_utc=t0, end_utc=t0 + 300).observations, ())
        with self.assertRaises(ValueError):
            parse_catalog('{"not": "a list"}')


class HeatpumpClientTest(unittest.TestCase):
    def test_client_aligns_start_end_chunks_30d_and_fetches_catalog_and_feeds(self):
        t0 = 1704067200
        # 2-day range with chunk_days=1 -> 2 chunk requests, unaligned inputs aligned to 300s.
        def handler(url: str, _hdrs: Mapping[str, str] | None) -> bytes:
            parsed = urlparse(url)
            if parsed.path.endswith("/system/list/public.json"):
                return json.dumps([{"id": 42, "location": "Bristol"}]).encode()
            if parsed.path.endswith("/timeseries/available"):
                return json.dumps({"feeds": {"heatpump_elec": {"start_time": t0, "end_time": t0 + 172800}}}).encode()
            qs = parse_qs(parsed.query)
            s = int(qs["start"][0])
            e = int(qs["end"][0])
            self.assertEqual((s % 300, e % 300, qs["interval"][0], qs["average"][0], qs["timeformat"][0]), (0, 0, "300", "1", "unix"))
            return json.dumps({"heatpump_elec": [[s, 1000.0], [e, 2000.0]]}).encode()

        http = FakeHttpClient(handler=handler)
        client = HeatpumpClient(http, base_url="https://hpm.test", chunk_days=1)
        self.assertEqual(client.fetch_catalog()[0].entity_id, "42")
        avail = client.fetch_available_feeds("42")
        assert avail is not None
        self.assertTrue(avail.has_target_feed)

        batch = client.fetch_timeseries("42", t0 + 17, t0 + 86400 + 299)
        ts_calls = [c for c in http.calls if "/timeseries/data" in c.url]
        self.assertEqual(len(ts_calls), 2)
        self.assertEqual(len(batch.observations), 289)  # [t0, t0 + 86400 + 300) = 289 slots
        kw0, kw288 = batch.observations[0].load_kw, batch.observations[288].load_kw
        assert kw0 is not None and kw288 is not None
        self.assertAlmostEqual(kw0, 1.0)
        self.assertAlmostEqual(kw288, 1.0)
        self.assertEqual(client.fetch_timeseries("42", t0, t0 + 300, feeds=()).observations, ())
        with self.assertRaises(ValueError):
            HeatpumpClient(http, chunk_days=0)

    def test_heatpump_source_plan_backfill_orders_chunks_chronologically(self):
        t0 = 1704067200  # 2024-01-01T00:00:00Z
        t_end = t0 + 45 * 86400

        def handler(url: str, _hdrs: Mapping[str, str] | None) -> bytes:
            if url.endswith("/system/list/public.json"):
                return json.dumps([
                    {"id": 10, "location": "Sys10"},
                    {"id": 2, "location": "Sys2"},
                ]).encode()
            if "/timeseries/available" in url:
                return json.dumps({"feeds": {"heatpump_elec": {"start_time": t0, "end_time": t_end}}}).encode()
            raise AssertionError(f"Unexpected URL: {url}")

        src = HeatpumpSource(HeatpumpClient(FakeHttpClient(handler=handler)))
        plan = src.plan_backfill(date(2024, 1, 1), date(2024, 2, 20), workers=1)
        starts = [u.payload[2] for u in plan.units]  # type: ignore[index]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual([u.payload[0] for u in plan.units[:2]], ["2", "10"])  # type: ignore[index]
