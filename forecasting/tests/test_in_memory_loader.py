"""Boundary tests for `forecasting.in_memory_loader`."""
from __future__ import annotations

import unittest

from forecasting.in_memory_loader import InMemorySeriesData
from forecasting.models import CovariatePoint, HistoryPoint, SeriesRef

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


if __name__ == "__main__":
    unittest.main()
