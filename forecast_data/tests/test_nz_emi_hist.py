import unittest
from datetime import date, datetime, timezone

from forecast_data.models import Quality, to_epoch_utc
from forecast_data.sources.nz_emi_common import NZ_SOURCE_ID, Island, ReconciliationType
from forecast_data.sources.nz_emi_hist import (
    NzEmiHistoricalClient,
    dispatch_csv_url,
    find_latest_nsp_url,
    nz_trading_day_grid_utc,
    parse_dispatch_csv,
    parse_nsp_csv,
)
from forecast_data.tests.fakes import FakeHttpClient

DISPATCH_HEADER = (
    "TradingDate,TradingPeriodNumber,IntervalDateTime,RunDateTime,CaseTypeCode,"
    "CaseID,PointOfConnectionCode,UnitCode,PlantName,Island,LoadMegawatts,"
    "InitialMegawatts,GenerationMegawatts,LocationFactor,DollarsPerMegawattHour,"
    "IsDeadFlag,IsDisconnectedFlag"
)

NSP_HEADER = (
    "Current flag,NSP,NSP replaced by,POC code,Network participant,"
    "Embedded under POC code,Embedded under network participant,"
    "Reconciliation type,X flow,I flow,Description,NZTM easting,NZTM northing,"
    "Network reporting region ID,Network reporting region,Zone,Island,"
    "Start date,Start TP,End date,End TP"
)


class NzEmiHistoricalParserTest(unittest.TestCase):
    def test_nz_trading_day_grid_utc_normal_and_dst_transitions(self):
        normal = nz_trading_day_grid_utc(date(2026, 12, 4))
        spring = nz_trading_day_grid_utc(date(2026, 9, 27))
        fall = nz_trading_day_grid_utc(date(2026, 4, 5))
        self.assertEqual((len(normal), len(spring), len(fall)), (288, 276, 300))
        self.assertEqual(normal[0], to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc)))
        self.assertEqual(normal[-1], to_epoch_utc(datetime(2026, 12, 4, 10, 55, tzinfo=timezone.utc)))

    def test_parse_dispatch_csv_filters_rtd_sums_multi_unit_and_fills_missing(self):
        csv_bytes = ("\ufeff" + "\n".join([
            DISPATCH_HEADER,
            "2026-12-04,1,2026-12-04T00:00:00.000+13:00,2026-12-03T23:59:02+13:00,RTD,1,ARI1102,ARI0,Arapuni,North Island,0.0,23.7,20.0,1.15,20.41,N,N",
            "2026-12-04,1,2026-12-04T00:00:00.000+13:00,2026-12-03T23:59:02+13:00,RTD,1,ARI1102,N/A,N/A,North Island,7.461,7.5,0.0,1.15,20.41,Y,N",
            "2026-12-04,1,2026-12-04T00:00:00.000+13:00,2026-12-03T23:59:02+13:00,RTD,1,ABY0111,N/A,N/A,South Island,-3.800,-3.8,0.0,0.98,240.51,N,Y",
            "2026-12-04,1,2026-12-04T00:00:00.000+13:00,2026-12-03T23:59:02+13:00,PRSS,2,ABY0111,N/A,N/A,South Island,999.0,0,0,1.0,1.0,N,N",
        ])).encode("utf-8")

        batch = parse_dispatch_csv(csv_bytes)
        self.assertEqual(batch.trading_date, date(2026, 12, 4))
        self.assertEqual(len(batch.observations), 288 * 2)

        t0 = to_epoch_utc(datetime(2026, 12, 3, 11, 0, tzinfo=timezone.utc))
        obs_by_key = {(o.timestamp_utc, o.entity_id): o for o in batch.observations}
        ari_kw = obs_by_key[(t0, "ARI1102")].load_kw
        aby_kw = obs_by_key[(t0, "ABY0111")].load_kw
        assert ari_kw is not None and aby_kw is not None
        self.assertAlmostEqual(ari_kw, 7461.0)
        self.assertAlmostEqual(aby_kw, -3800.0)
        self.assertEqual(obs_by_key[(t0, "ARI1102")].quality, Quality.RECONCILED)
        self.assertEqual(obs_by_key[(t0, "ARI1102")].source, NZ_SOURCE_ID)

        missing_ari = [o for o in batch.observations if o.entity_id == "ARI1102" and o.is_missing]
        self.assertEqual(len(missing_ari), 287)
        self.assertTrue(all(o.load_kw is None for o in missing_ari))

        cov_map = {(c.timestamp_utc, c.entity_id, c.name): c.value for c in batch.covariates}
        self.assertAlmostEqual(cov_map[(t0, "ARI1102", "generation_kw")], 20000.0)
        self.assertAlmostEqual(cov_map[(t0, "ARI1102", "price_nzd_per_mwh")], 20.41)
        self.assertEqual(cov_map[(t0, "ARI1102", "is_dead")], 1.0)
        self.assertNotIn((t0, "ARI1102", "is_disconnected"), cov_map)
        self.assertEqual(cov_map[(t0, "ABY0111", "is_disconnected")], 1.0)
        self.assertNotIn((t0, "ABY0111", "is_dead"), cov_map)

    def test_parse_dispatch_csv_preserves_both_fallback_dst_offsets(self):
        csv_text = "\n".join([
            DISPATCH_HEADER,
            "2026-04-05,5,2026-04-05T02:00:00.000+13:00,2026-04-05T01:59:02+13:00,RTD,1,ALB0331,N/A,N/A,North Island,50.0,50,0,1.0,40.0,N,N",
            "2026-04-05,7,2026-04-05T02:00:00.000+12:00,2026-04-05T01:59:02+12:00,RTD,2,ALB0331,N/A,N/A,North Island,45.0,45,0,1.0,35.0,N,N",
        ])
        batch = parse_dispatch_csv(csv_text)
        self.assertEqual(len(batch.observations), 300)
        obs_by_ts = {o.timestamp_utc: o for o in batch.observations if not o.is_missing}
        t_nzdt = to_epoch_utc(datetime(2026, 4, 4, 13, 0, tzinfo=timezone.utc))
        t_nzst = to_epoch_utc(datetime(2026, 4, 4, 14, 0, tzinfo=timezone.utc))
        self.assertEqual(set(obs_by_ts), {t_nzdt, t_nzst})
        nzdt_kw = obs_by_ts[t_nzdt].load_kw
        nzst_kw = obs_by_ts[t_nzst].load_kw
        assert nzdt_kw is not None and nzst_kw is not None
        self.assertAlmostEqual(nzdt_kw, 50000.0)
        self.assertAlmostEqual(nzst_kw, 45000.0)

    def test_parse_dispatch_csv_keeps_only_latest_rtd_run_per_interval(self):
        csv_text = "\n".join([
            DISPATCH_HEADER,
            "2026-12-10,1,2026-12-10T01:00:00.000+13:00,2026-12-10T00:59:00.000+13:00,RTD,172,HLY2201,N/A,N/A,North Island,5.0,5,0.0,1.0,10.0,Y,N",
            "2026-12-10,1,2026-12-10T01:00:00.000+13:00,2026-12-10T00:59:00.000+13:00,RTD,172,OLD0111,N/A,N/A,North Island,9.0,9,0.0,1.0,10.0,N,N",
            "2026-12-10,1,2026-12-10T01:00:00.000+13:00,2026-12-10T01:02:25.000+13:00,RTD,174,HLY2201,HLY91,Huntly,North Island,20.0,20,0.0,1.0,25.0,N,N",
            "2026-12-10,1,2026-12-10T01:00:00.000+13:00,2026-12-10T01:02:25.000+13:00,RTD,174,HLY2201,N/A,N/A,North Island,2.5,2.5,15.0,1.0,25.0,N,N",
            "2026-12-10,1,2026-12-10T01:00:00.000+13:00,2026-12-10T01:01:28.000+13:00,RTD,173,HLY2201,N/A,N/A,North Island,99.0,99,99.0,1.0,99.0,N,Y",
            "2026-12-10,1,2026-12-10T01:05:00.000+13:00,2026-12-10T01:04:00.000+13:00,RTD,9,HLY2201,N/A,N/A,North Island,11.0,11,0.0,1.0,20.0,N,N",
            "2026-12-10,1,2026-12-10T01:05:00.000+13:00,2026-12-10T01:04:00.000+13:00,RTD,10,HLY2201,N/A,N/A,North Island,12.0,12,0.0,1.0,22.0,N,N",
        ])
        batch = parse_dispatch_csv(csv_text)
        t0 = to_epoch_utc(datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc))
        t1 = t0 + 300
        present = {(o.timestamp_utc, o.entity_id): o.load_kw for o in batch.observations if not o.is_missing}
        self.assertEqual(present, {(t0, "HLY2201"): 22500.0, (t1, "HLY2201"): 12000.0})
        self.assertNotIn("OLD0111", {o.entity_id for o in batch.observations})
        cov_map = {(c.timestamp_utc, c.entity_id, c.name): c.value for c in batch.covariates}
        self.assertEqual(cov_map[(t0, "HLY2201", "generation_kw")], 15000.0)
        self.assertEqual(cov_map[(t0, "HLY2201", "price_nzd_per_mwh")], 25.0)
        self.assertNotIn((t0, "HLY2201", "is_dead"), cov_map)
        self.assertNotIn((t0, "HLY2201", "is_disconnected"), cov_map)
        self.assertEqual(cov_map[(t1, "HLY2201", "price_nzd_per_mwh")], 22.0)

    def test_parse_dispatch_csv_handles_empty_or_non_rtd_only(self):
        csv_text = "\n".join([
            DISPATCH_HEADER,
            "2026-12-04,1,2026-12-04T00:00:00.000+13:00,2026-12-03T23:59:02+13:00,WDS,1,ALB0331,N/A,N/A,North Island,10,10,0,1,1,N,N",
        ])
        batch = parse_dispatch_csv(csv_text, trading_date=date(2026, 12, 4))
        self.assertEqual((batch.observations, batch.covariates), ((), ()))
        self.assertEqual(parse_dispatch_csv("", trading_date=date(2026, 12, 4)).observations, ())
        self.assertEqual(parse_dispatch_csv(DISPATCH_HEADER).observations, ())

    def test_parse_dispatch_csv_reordered_minimal_cols_spring_dst_and_missing_required(self):
        csv_text = "\n".join([
            "PointOfConnectionCode,CaseTypeCode,IntervalDateTime,LoadMegawatts,IsDeadFlag,TradingDate",
            " OTA2201 , rtd , 2026-09-27T01:55:00+12:00 , 12.5 , y , 2026-09-27 ",
            " OTA2201 , RTD , 2026-09-27T03:00:00+13:00 , 10.0 , n , 2026-09-27 ",
            "SHORT_ROW",
        ])
        batch = parse_dispatch_csv(csv_text)
        self.assertEqual((batch.trading_date, len(batch.observations)), (date(2026, 9, 27), 276))
        present = {o.timestamp_utc: o.load_kw for o in batch.observations if not o.is_missing}
        t_before = to_epoch_utc(datetime(2026, 9, 26, 13, 55, tzinfo=timezone.utc))
        t_after = to_epoch_utc(datetime(2026, 9, 26, 14, 0, tzinfo=timezone.utc))
        self.assertEqual(present, {t_before: 12500.0, t_after: 10000.0})
        self.assertEqual([(c.timestamp_utc, c.name, c.value) for c in batch.covariates], [(t_before, "is_dead", 1.0)])

        with self.assertRaises(KeyError):
            parse_dispatch_csv("CaseTypeCode,PointOfConnectionCode\nRTD,OTA2201\n")

    def test_parse_nsp_csv_handles_all_types_effective_dates_and_empty_region(self):
        csv_text = "\n".join([
            NSP_HEADER,
            "1,ABY0111ALPEGN,,ABY0111,ALPE,,,GN,1,1,ALBURY,1424393,5097839,32,South Canterbury (Alpine Energy),LSI,SI,2012-01-01,1,,",
            "1,AKL0331AIALEN,,AKL0331,AIAL,MNG0331,VECT,EN,1,0,AUCKLAND AIRPORT,1762701,5907699,4,Auckland (Vector),UNI,NI,2020-01-01,1,2025-12-31,48",
            "1,ASY0111MPASGD,,ASY0111,MPAS,,,GD,1,1,ASHLEY,1560000,5200000,29,North Canterbury,USI,SI,2020-01-01,1,,",
            "1,HAM0331RUAKGN,,HAM0331,RUAK,,,GN,1,1,HAMILTON,,,0,,CNI,NI,2026-05-01,1,,",
            "1,WAI0331HEDLGN,,WAI0331,HEDL,,,GN,1,1,WAIKATO,,,0,,,NI,2026-02-17,1,,",
        ])
        rows = parse_nsp_csv(csv_text)
        self.assertEqual(len(rows), 5)
        self.assertEqual((rows[0].poc, rows[0].island, rows[0].reconciliation_type, rows[0].end_date), ("ABY0111", Island.SI, ReconciliationType.GN, None))
        self.assertTrue(rows[0].include_in_parent_rollup)
        self.assertEqual((rows[1].embedded_under_poc, rows[1].end_date), ("MNG0331", date(2025, 12, 31)))
        self.assertFalse(rows[1].include_in_parent_rollup)
        self.assertEqual(rows[2].reconciliation_type, ReconciliationType.GD)
        self.assertTrue(rows[2].include_in_parent_rollup)
        self.assertEqual(rows[3].region, "CNI")
        self.assertEqual(rows[4].region, "Unknown")

    def test_parse_nsp_csv_maps_blank_island_to_unknown_and_skips_malformed_rows(self):
        csv_text = "\n".join([
            NSP_HEADER,
            "1,ABY0111ALPEGN,,ABY0111,ALPE,,,GN,1,1,ALBURY,1424393,5097839,32,South Canterbury,LSI,SI,2012-01-01,1,,",
            "1,TRU2201RHUIGG,,TRU2201,RHUI,,,GG,0,1,TE RAHUI SOLAR FARM,,,0,,,,2026-12-08,1,,",
            "1,PMU0011PPNZEN,,PMU0011,PPNZ,PEN1101,VECT,EN,1,0,PENROSE EMBEDDED,,,0,,,,2027-03-01,1,,",
            "",
            "," * 22,
            "0,PMU0011PPNZEN,,PMU0011,PPNZ,PEN1101,VECT,EN,1,0,SHIFTED,DESC,,,0,,,,,01/03/2027,1,,",
            "1,BAD0001TESTXX,,BAD0001,TEST,,,XX,1,1,BAD TYPE,,,0,,UNI,NI,2026-01-01,1,,",
            "1,BAD0002TESTGN,,BAD0002,TEST,,,GN,1,1,BAD DATES,,,0,,UNI,NI,2026-05-01,1,2026-04-01,1",
        ])
        with self.assertLogs("forecast_data.sources.nz_emi_hist", level="WARNING") as logs:
            rows = parse_nsp_csv(csv_text)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(logs.output), 3)
        self.assertEqual((rows[1].poc, rows[1].island, rows[1].region, rows[1].include_in_parent_rollup), ("TRU2201", Island.UNKNOWN, "Unknown", True))
        self.assertEqual((rows[2].poc, rows[2].island, rows[2].embedded_under_poc, rows[2].include_in_parent_rollup), ("PMU0011", Island.UNKNOWN, "PEN1101", False))

    def test_parse_nsp_csv_rejects_missing_headers_empty_valid_or_excessive_errors(self):
        with self.assertRaises(ValueError):
            parse_nsp_csv("")
        with self.assertRaises(ValueError):
            parse_nsp_csv("POC code,Network participant,Start date\nOTA2201,VECT,2020-01-01\n")
        self.assertEqual(parse_nsp_csv(NSP_HEADER + "\n"), ())

        all_bad = "\n".join([
            NSP_HEADER,
            "1,BAD0001TESTXX,,BAD0001,TEST,,,XX,1,1,BAD,,,0,,UNI,NI,2026-01-01,1,,",
        ])
        with self.assertLogs("forecast_data.sources.nz_emi_hist", level="WARNING"), self.assertRaises(ValueError):
            parse_nsp_csv(all_bad)

        valid_line = "1,ABY0111ALPEGN,,ABY0111,ALPE,,,GN,1,1,ALBURY,1,1,32,South Canterbury,LSI,SI,2012-01-01,1,,"
        bad_line = "1,BAD0001TESTGN,,BAD0001,TEST,,,GN,1,1,BAD,,,0,,UNI,BADISL,2026-01-01,1,,"
        too_many_small = "\n".join([NSP_HEADER, valid_line, *(bad_line for _ in range(6))])
        with self.assertLogs("forecast_data.sources.nz_emi_hist", level="WARNING"), self.assertRaises(ValueError):
            parse_nsp_csv(too_many_small)

        at_limit = "\n".join([NSP_HEADER, *(valid_line for _ in range(114)), *(bad_line for _ in range(6))])
        with self.assertLogs("forecast_data.sources.nz_emi_hist", level="WARNING"):
            self.assertEqual(len(parse_nsp_csv(at_limit)), 114)
        over_limit = "\n".join([NSP_HEADER, *(valid_line for _ in range(113)), *(bad_line for _ in range(7))])
        with self.assertLogs("forecast_data.sources.nz_emi_hist", level="WARNING"), self.assertRaises(ValueError):
            parse_nsp_csv(over_limit)

    def test_find_latest_nsp_url_and_client_fetch(self):
        html = (
            '<a href="20261203_NetworkSupplyPointsTable.csv">old</a>'
            '<a href="20261205_NetworkSupplyPointsTable.csv">new</a>'
        )
        nsp_dir = "https://emi.test/nsp"
        self.assertEqual(find_latest_nsp_url(html, nsp_dir), "https://emi.test/nsp/20261205_NetworkSupplyPointsTable.csv")
        with self.assertRaises(ValueError):
            find_latest_nsp_url("<html>no links</html>", nsp_dir)

        day = date(2026, 12, 4)
        disp_url = dispatch_csv_url(day, "https://emi.test/dispatch")
        self.assertEqual(disp_url, "https://emi.test/dispatch/2026/20261204_DispatchNodalPricesAndVolumes.csv")

        http = FakeHttpClient({
            disp_url: (DISPATCH_HEADER + "\n2026-12-04,1,2026-12-04T00:00:00+13:00,2026-12-03T23:59:00+13:00,RTD,1,ALB0331,N/A,N/A,North Island,10.0,10,0,1,50,N,N\n").encode(),
            nsp_dir: html.encode(),
            "https://emi.test/nsp/20261205_NetworkSupplyPointsTable.csv": (NSP_HEADER + "\n1,ALB0331UNETGN,,ALB0331,UNET,,,GN,1,1,ALBANY,1,1,3,Waitemata,UNI,NI,2020-08-14,1,,\n").encode(),
            "https://emi.test/nsp/20261203_NetworkSupplyPointsTable.csv": (NSP_HEADER + "\n1,ABY0111ALPEGN,,ABY0111,ALPE,,,GN,1,1,ALBURY,1,1,32,South Canterbury,LSI,SI,2012-01-01,1,,\n").encode(),
        })
        client = NzEmiHistoricalClient(http, dispatch_base_url="https://emi.test/dispatch", nsp_dir_url=nsp_dir)
        batch = client.fetch_dispatch_day(day)
        self.assertEqual(len(batch.observations), 288)
        self.assertEqual(client.fetch_nsp_table()[0].poc, "ALB0331")
        self.assertEqual(client.fetch_nsp_table(as_of=date(2026, 12, 3))[0].poc, "ABY0111")
