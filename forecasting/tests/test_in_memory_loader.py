"""Boundary tests for `forecasting.in_memory_loader`."""
from __future__ import annotations

import unittest

from forecasting.base import ContextLoader
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import CovariatePoint, HistoryPoint, HistorySpec, SeriesRef

T0 = 1_764_547_200


class InMemorySeriesDataTest(unittest.TestCase):
    def test_validates_timezone_ordering_covariates_and_children(self) -> None:
        net = SeriesRef("nz_emi", "network", "VECTOR")
        c1 = InMemorySeriesData(SeriesRef("nz_emi", "entity", "OTA2201"), "Pacific/Auckland")
        rec = InMemorySeriesData(
            net, "Pacific/Auckland",
            points=(HistoryPoint(T0, 10.0, 1), HistoryPoint(T0 + 300, None, 0)),
            covariates=(("price", (CovariatePoint(T0, 50.0),)),),
            children=(c1,),
        )
        self.assertEqual(set(rec.covariate_map), {"price"})

        for kwargs in [
            dict(series=net, timezone="Bad/Zone"),
            dict(series=net, timezone="UTC", points=(HistoryPoint(T0 + 300, 1.0, 1), HistoryPoint(T0, 1.0, 1))),
            dict(series=net, timezone="UTC", covariates=(("p", ()), ("p", ()))),
            dict(series=net, timezone="UTC", children=(c1, c1)),
            dict(series=net, timezone="UTC", children=(InMemorySeriesData(SeriesRef("heatpump", "entity", "H1"), "UTC"),)),
            dict(series=net, timezone="UTC", cohort_size=-1),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                InMemorySeriesData(**kwargs)  # type: ignore[arg-type]


def _make_loader() -> InMemoryContextLoader:
    net, total = SeriesRef("nz_emi", "network", "VECTOR"), SeriesRef("nz_emi", "total", "NZ")
    c1 = InMemorySeriesData(
        SeriesRef("nz_emi", "entity", "OTA2201"), "Pacific/Auckland",
        points=(HistoryPoint(T0, 10.0, 1), HistoryPoint(T0 + 300, 12.0, 1), HistoryPoint(T0 + 600, 99.0, 1)),
        covariates=(("price", (CovariatePoint(T0, 50.0), CovariatePoint(T0 + 600, 88.0))),),
    )
    c2 = InMemorySeriesData(
        SeriesRef("nz_emi", "entity", "PEN0331"), "Pacific/Auckland",
        points=(HistoryPoint(T0, 5.0, 1), HistoryPoint(T0 + 300, None, 0), HistoryPoint(T0 + 600, 77.0, 1)),
    )
    net_data = InMemorySeriesData(
        net, "Pacific/Auckland",
        points=(HistoryPoint(T0, 15.0, 2), HistoryPoint(T0 + 300, None, 0), HistoryPoint(T0 + 600, 176.0, 2)),
        covariates=(("price", (CovariatePoint(T0, 50.0), CovariatePoint(T0 + 300, 55.0), CovariatePoint(T0 + 600, 99.0))),),
        children=(c1, c2),
    )
    total_data = InMemorySeriesData(total, "Pacific/Auckland", points=(HistoryPoint(T0, 15.0, 2),))
    return InMemoryContextLoader((net_data, total_data, c1), default_keys={("nz_emi", "total"): "NZ"})


class InMemoryContextLoaderTest(unittest.TestCase):
    def test_protocol_resolve_list_and_load_actual(self) -> None:
        loader = _make_loader()
        self.assertIsInstance(loader, ContextLoader)
        self.assertEqual(loader.resolve_series(SeriesRef("nz_emi", "total")), SeriesRef("nz_emi", "total", "NZ"))
        self.assertEqual(loader.list_series("nz_emi", "network"), (SeriesRef("nz_emi", "network", "VECTOR"),))
        self.assertEqual(loader.list_series("nz_emi", "entity"), (SeriesRef("nz_emi", "entity", "OTA2201"),))
        self.assertEqual(loader.load_actual(SeriesRef("nz_emi", "network", "VECTOR"), T0 + 600), HistoryPoint(T0 + 600, 176.0, 2))
        self.assertIsNone(loader.load_actual(SeriesRef("nz_emi", "network", "VECTOR"), T0 + 900))
        with self.assertRaises(ValueError):
            loader.resolve_series(SeriesRef("nz_emi", "network", "UNKNOWN"))

    def test_zero_lookahead_leakage_raw_none_and_children_capping(self) -> None:
        loader = _make_loader()
        net = SeriesRef("nz_emi", "network", "VECTOR")
        spec = HistorySpec(lookback_seconds=600, covariates=("price",), include_children=True, children_lookback_seconds=300)
        ctx = loader.load_context(net, as_of_utc=T0 + 300, history_spec=spec)
        self.assertEqual(ctx.target.points, (HistoryPoint(T0, 15.0, 2), HistoryPoint(T0 + 300, None, 0)))
        self.assertEqual(ctx.target.covariate("price"), (CovariatePoint(T0, 50.0), CovariatePoint(T0 + 300, 55.0)))
        self.assertEqual([c.series.key for c in ctx.children], ["OTA2201", "PEN0331"])
        self.assertEqual(ctx.children[0].points, (HistoryPoint(T0 + 300, 12.0, 1),))
        self.assertEqual(ctx.children[0].covariate("price"), ())
        self.assertEqual(ctx.children[1].points, (HistoryPoint(T0 + 300, None, 0),))

    def test_zero_lookback_and_rejection_cases(self) -> None:
        loader = _make_loader()
        net = SeriesRef("nz_emi", "network", "VECTOR")
        empty = loader.load_context(net, as_of_utc=T0 + 300, history_spec=HistorySpec(lookback_seconds=0))
        self.assertEqual(empty.target.points, ())
        with self.assertRaises(ValueError):
            loader.load_context(net, as_of_utc=T0 + 300, history_spec=HistorySpec(covariates=("unknown",)))
        with self.assertRaises(ValueError):
            loader.list_series("nz_emi", "network", cohort_before_utc=T0)
        with self.assertRaises(ValueError):
            InMemoryContextLoader((InMemorySeriesData(net, "UTC"), InMemorySeriesData(net, "UTC")))


if __name__ == "__main__":
    unittest.main()
