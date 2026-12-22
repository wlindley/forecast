from __future__ import annotations

import json
import unittest
from collections.abc import Sequence
from datetime import date, datetime, timezone

from forecast_data.models import (
    CatalogBatch, Covariate, CovariateSpec, Entity, HierarchyEntry,
    HierarchyLevel, Observation, Quality, RollupAgg, SourceBatch, SourceSpec,
    to_epoch_utc,
)
from forecast_data.sources.base import (
    BackfillPlan, BackfillUnit, DataSource, PollBatch, PollContext,
    ReconcileUnit, SourceAuthError,
)
from forecast_data.sources.heatpump import HeatpumpClient, HeatpumpSource
from forecast_data.sources.nyiso import NyisoSource
from forecast_data.sources.nyiso_client import NyisoClient
from forecast_data.sources.nyiso_common import NYISO_ZONES
from forecast_data.sources.nz_emi import NzEmiSource, nsp_rows_to_catalog
from forecast_data.sources.nz_emi_common import Island, NzHierarchyRow, ReconciliationType
from forecast_data.sources.nz_emi_hist import DEFAULT_NSP_DIR_URL, NzEmiHistoricalClient, dispatch_csv_url
from forecast_data.sources.nz_emi_live import NzEmiLiveClient
from forecast_data.sources.registry import (
    create_default_sources, default_registry, default_source_specs,
)
from forecast_data.tests.fakes import FakeHttpClient, make_http_error

T0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
SYNTH_SPEC = SourceSpec(
    source_id="caiso_sim",
    display_name="CAISO Sim",
    timezone="America/Los_Angeles",
    earliest_date=date(2026, 1, 1),
    covariates=(CovariateSpec("solar_kw", "Solar (kW)", RollupAgg.SUM),),
    hierarchy_levels=(HierarchyLevel("total", "CAISO Total", default_key="CAISO"), HierarchyLevel("tac", "TAC")),
    entity_level_label="Sub-LAP",
    supports_live=True,
    supports_reconcile=False,
)


class SyntheticIsoSource(DataSource):

    @property
    def spec(self) -> SourceSpec:
        return SYNTH_SPEC

    def fetch_catalog(self) -> CatalogBatch:
        return CatalogBatch(
            entities=(Entity("caiso_sim", "PGE_1", "PG&E Bay"),),
            hierarchy=(
                HierarchyEntry("caiso_sim", "PGE_1", "total", "CAISO", date(2026, 1, 1)),
                HierarchyEntry("caiso_sim", "PGE_1", "tac", "PGE", date(2026, 1, 1)),
            ),
        )

    def plan_backfill(
        self, start_date: date, end_date: date, *, entity_ids: Sequence[str] | None = None,
        workers: int = 1, known_entities: Sequence[Entity] = (),
    ) -> BackfillPlan:
        del entity_ids, workers, known_entities
        return BackfillPlan("day", (BackfillUnit(start_date.isoformat(), start_date),))

    def fetch_backfill_unit(self, unit: BackfillUnit) -> SourceBatch:
        del unit
        return SourceBatch(
            observations=(Observation(T0, "caiso_sim", "PGE_1", 500.0, False, Quality.RECONCILED),),
            covariates=(Covariate(T0, "caiso_sim", "PGE_1", "solar_kw", 120.0, Quality.RECONCILED),),
        )

    def fetch_live(self, ctx: PollContext) -> PollBatch:
        return PollBatch(SourceBatch(
            observations=(Observation(T0, "caiso_sim", "PGE_1", 510.0, False, Quality.LIVE),),
            covariates=(Covariate(T0, "caiso_sim", "PGE_1", "solar_kw", 125.0, Quality.LIVE),),
        ), new_cursor=str(T0))

    def plan_reconcile(self, now_utc: datetime, days_back: int) -> tuple[ReconcileUnit, ...]:
        del now_utc, days_back
        return ()

    def fetch_reconcile_unit(self, unit: ReconcileUnit) -> SourceBatch | None:
        del unit
        return None


def _build_nz_source(*, with_live: bool = True) -> NzEmiSource:
    d1 = date(2026, 12, 1)
    nsp_url = f"{DEFAULT_NSP_DIR_URL}/20261204_NetworkSupplyPointsTable.csv"
    nsp_csv = (
        "POC code,Network participant,Island,Network reporting region,Zone,"
        "Reconciliation type,Start date,End date,Embedded under POC code\n"
        "OTA2201,VECT,NI,Auckland,1,GN,2020-09-10,,\n"
        "EMB0111,ENET,NI,Auckland,1,EN,2020-09-10,,OTA2201\n"
    ).encode()
    disp_csv = (
        "TradingDate,TradingPeriod,IntervalDateTime,CaseTypeCode,PointOfConnectionCode,"
        "UnitCode,LoadMegawatts,GenerationMegawatts,DollarsPerMegawattHour,IsDeadFlag,IsDisconnectedFlag\n"
        "2026-12-01,1,2026-12-01T00:00:00+13:00,RTD,OTA2201,N/A,1.5,0.2,65.0,Y,N\n"
        "2026-12-01,1,2026-12-01T00:00:00+13:00,RTD,EMB0111,N/A,0.3,0.0,65.0,N,N\n"
    ).encode()
    live_json = json.dumps([{
        "FiveMinuteIntervalDatetime": "2026-12-01T00:00:00",
        "RunDateTime": "2026-11-30T11:00:05Z",
        "PointOfConnectionCode": "OTA2201",
        "SPDLoadMegawatt": 1.4, "SPDGenerationMegawatt": 0.1, "DollarsPerMegawattHour": 60.0,
    }]).encode()

    def handler(url: str, _hdrs: object) -> bytes:
        if "real-time-dispatch" in url:
            return live_json
        routes = {DEFAULT_NSP_DIR_URL: b'<a href="20261204_NetworkSupplyPointsTable.csv">nsp</a>', nsp_url: nsp_csv, dispatch_csv_url(d1): disp_csv}
        if url in routes:
            return routes[url]
        raise make_http_error(404, url)

    http = FakeHttpClient(handler=handler)
    return NzEmiSource(NzEmiHistoricalClient(http), NzEmiLiveClient(http, "key") if with_live else None)


def _build_hpm_source() -> HeatpumpSource:
    def handler(url: str, _hdrs: object) -> bytes:
        if url.endswith("/system/list/public.json"):
            return json.dumps([{"id": 10, "location": "York", "last_updated": T0}]).encode()
        if "timeseries/available" in url:
            return json.dumps({"feeds": {"heatpump_elec": {"start_time": T0, "end_time": T0 + 600}}}).encode()
        if "timeseries/data" in url:
            return json.dumps({"heatpump_elec": [[T0, 1500.0]], "heatpump_outsideT": [[T0, 5.5]]}).encode()
        raise make_http_error(404, url)

    return HeatpumpSource(HeatpumpClient(FakeHttpClient(handler=handler)))


def _build_nyiso_source() -> NyisoSource:
    header = '"Time Stamp","Time Zone","Name","PTID","Load"\n'

    def handler(url: str, _hdrs: object) -> bytes:
        token = url.rsplit("pal-", 1)[1].split(".", 1)[0]
        day = f"{token[4:6]}/{token[6:8]}/{token[0:4]}"
        rows = [f'"{day} 00:00:00","EST","{z.name}",{z.ptid},100.0\n' for z in NYISO_ZONES]
        if token == "20261130":
            rows.extend(f'"{day} 19:00:00","EST","{z.name}",{z.ptid},105.0\n' for z in NYISO_ZONES)
        return (header + "".join(rows)).encode("utf-8")

    return NyisoSource(NyisoClient(FakeHttpClient(handler=handler)))


class DataSourceContractTest(unittest.TestCase):
    def test_all_adapters_conform_to_data_source_contract(self) -> None:
        d1 = date(2026, 12, 1)
        now_dt = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
        for src in (_build_nz_source(), _build_hpm_source(), _build_nyiso_source(), SyntheticIsoSource()):
            with self.subTest(source=src.spec.source_id):
                self.assertIsInstance(src, DataSource)
                sid = src.spec.source_id
                cat = src.fetch_catalog()
                self.assertTrue(cat.entities)
                self.assertTrue(all(e.source == sid for e in cat.entities))
                self.assertTrue(all(h.source == sid for h in cat.hierarchy))

                plan = src.plan_backfill(d1, d1, workers=1, known_entities=cat.entities)
                self.assertTrue(plan.units)
                batch = src.fetch_backfill_unit(plan.units[0])
                self.assertTrue(batch.observations)
                self.assertTrue(all(o.source == sid for o in batch.observations))
                self.assertTrue(all(c.source == sid and c.name in src.spec.covariate_map for c in batch.covariates))

                poll = src.fetch_live(PollContext(now_utc=T0 + 300, known_entities=cat.entities, workers=1))
                self.assertTrue(all(o.source == sid for o in poll.batch.observations))

                rec_units = src.plan_reconcile(now_dt, days_back=2)
                self.assertEqual(bool(rec_units), src.spec.supports_reconcile)
                if rec_units:
                    rec_batch = src.fetch_reconcile_unit(rec_units[0])
                    if rec_batch is not None:
                        self.assertTrue(all(o.source == sid for o in rec_batch.observations))

    def test_nz_adapter_hierarchy_filtering_auth_and_404_reconcile(self) -> None:
        cat = nsp_rows_to_catalog([
            NzHierarchyRow("OTA2201", "VECT", Island.NI, "Auckland", ReconciliationType.GN, date(2020, 1, 1)),
            NzHierarchyRow("EMB0111", "ENET", Island.NI, "Auckland", ReconciliationType.EN, date(2020, 1, 1), embedded_under_poc="OTA2201"),
            NzHierarchyRow("TRU2201", "RHUI", Island.UNKNOWN, "Unknown", ReconciliationType.GG, date(2026, 12, 8)),
        ])
        by_key = {(h.entity_id, h.level): h for h in cat.hierarchy}
        ent_by_id = {e.entity_id: e for e in cat.entities}
        self.assertTrue(by_key[("OTA2201", "total")].include_in_parent_rollup)
        self.assertEqual(by_key[("OTA2201", "total")].group_key, "NZ")
        self.assertFalse(by_key[("EMB0111", "total")].include_in_parent_rollup)
        self.assertFalse(by_key[("EMB0111", "region")].include_in_parent_rollup)
        self.assertEqual(by_key[("TRU2201", "island")].group_key, "Unknown")
        self.assertTrue(by_key[("TRU2201", "total")].include_in_parent_rollup)
        self.assertEqual(ent_by_id["TRU2201"].metadata_dict["island"], "Unknown")

        nz_no_live = _build_nz_source(with_live=False)
        with self.assertRaises(SourceAuthError):
            nz_no_live.fetch_live(PollContext(now_utc=T0))
        plan = nz_no_live.plan_backfill(date(2026, 12, 1), date(2026, 12, 1), entity_ids=["OTA2201"])
        filtered = nz_no_live.fetch_backfill_unit(plan.units[0])
        self.assertEqual({o.entity_id for o in filtered.observations}, {"OTA2201"})
        missing_unit = ReconcileUnit("2026-12-09", date(2026, 12, 9), T0, T0 + 300)
        self.assertIsNone(nz_no_live.fetch_reconcile_unit(missing_unit))

    def test_nz_fetch_live_honors_lookback_minutes_with_and_without_cursor(self) -> None:
        now = to_epoch_utc(datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc))
        cases = (
            (PollContext(now_utc=now, cursor=None, lookback_minutes=30, workers=1), 13),
            (PollContext(now_utc=now, cursor=None, lookback_minutes=120, workers=1), 25),
            (PollContext(now_utc=now, cursor=str(now - 300), overlap_minutes=15, lookback_minutes=30, workers=1), 5),
            (PollContext(now_utc=now, cursor=str(now - 300), overlap_minutes=15, lookback_minutes=120, workers=1), 25),
            (PollContext(now_utc=now, cursor=str(now + 1800), overlap_minutes=5, lookback_minutes=30, workers=1), 1),
        )
        for ctx, expected_calls in cases:
            with self.subTest(cursor=ctx.cursor, lookback=ctx.lookback_minutes):
                http = FakeHttpClient(handler=lambda _u, _h: b"[]")
                src = NzEmiSource(NzEmiHistoricalClient(http), NzEmiLiveClient(http, "key"))
                src.fetch_live(ctx)
                self.assertEqual(len(http.calls), expected_calls)

    def test_source_registry_defaults_and_validation(self) -> None:
        reg = default_registry()
        expected_ids = {"nz_emi", "heatpump", "nyiso"}
        spec_ids = [s.source_id for s in default_source_specs()]
        self.assertTrue(expected_ids.issubset(reg.source_ids))
        self.assertEqual(list(reg.source_ids), spec_ids)
        self.assertEqual(len(spec_ids), len(set(spec_ids)))
        workers_by_id = {s.source_id: s.default_workers for s in default_source_specs()}
        for sid in expected_ids:
            self.assertEqual(workers_by_id[sid], 4)
        sources = create_default_sources(FakeHttpClient(), {"NZ_EMI_API_KEY": "secret"})
        self.assertEqual(set(sources), set(spec_ids))
        reg.register(SYNTH_SPEC, lambda _h, _e: SyntheticIsoSource())
        self.assertEqual(reg.get_spec("caiso_sim"), SYNTH_SPEC)
        with self.assertRaises(ValueError):
            reg.register(SYNTH_SPEC, lambda _h, _e: SyntheticIsoSource())
        with self.assertRaises(ValueError):
            reg.get_spec("missing")
        with self.assertRaises(ValueError):
            reg.create("missing", FakeHttpClient())

    def test_nz_emi_hygiene_policy_bounds_and_guards(self) -> None:
        spec = default_registry().get_spec("nz_emi")
        self.assertTrue(spec.hygiene.is_valid_load(-500_000.0))
        self.assertTrue(spec.hygiene.is_valid_load(600_000.0))
        self.assertFalse(spec.hygiene.is_valid_load(-2_500_000.0))
        self.assertFalse(spec.hygiene.is_valid_load(2_500_000.0))
        self.assertFalse(spec.hygiene.is_valid_load(float("nan")))
        self.assertEqual(len(spec.hygiene.guards_for_level("total")), 1)
        self.assertEqual(len(spec.hygiene.guards_for_level("island")), 1)
        self.assertEqual(len(spec.hygiene.guards_for_level("region")), 1)
        self.assertEqual(len(spec.hygiene.guards_for_level("network")), 0)


if __name__ == "__main__":
    unittest.main()
