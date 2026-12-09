"""Boundary tests for `forecast_data.storage.query_helpers`."""
from __future__ import annotations

import pathlib
import unittest
from datetime import date, datetime, timezone

import duckdb

from forecast_data.models import HierarchyEntry, to_epoch_utc
from forecast_data.storage.query_helpers import (
    ResolvedHierarchySpan,
    hier_join_clauses,
    in_placeholders,
    load_hier_map,
    query_cohort_size,
    resolve_hierarchy_intervals,
    sql_quote,
)


class QueryHelpersTest(unittest.TestCase):
    def test_sql_quote_and_in_placeholders(self) -> None:
        self.assertEqual(sql_quote("Pacific/Auckland"), "Pacific/Auckland")
        self.assertEqual(sql_quote(pathlib.Path("/tmp/o'brien/a'b.parquet")), "/tmp/o''brien/a''b.parquet")
        self.assertEqual(in_placeholders(()), "")
        self.assertEqual(in_placeholders(("a", "b", "c")), "?, ?, ?")

    def test_query_cohort_size_counts_only_earlier_entities_for_source(self) -> None:
        with duckdb.connect(":memory:") as con:
            con.execute("CREATE TABLE v_entities (source VARCHAR, entity_id VARCHAR, first_seen_utc BIGINT)")
            con.executemany(
                "INSERT INTO v_entities VALUES (?, ?, ?)",
                [
                    ("heatpump", "1", 1000),
                    ("heatpump", "2", 2000),
                    ("heatpump", "3", None),
                    ("nz_emi", "OTA", 500),
                ],
            )
            self.assertEqual(query_cohort_size(con, "heatpump", 2000), 1)
            self.assertEqual(query_cohort_size(con, "heatpump", 2500), 2)
            self.assertEqual(query_cohort_size(con, "missing", 9999), 0)

    def test_load_hier_map_and_hier_join_clauses_full_vs_partial_window(self) -> None:
        t0 = to_epoch_utc(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc))
        t1 = t0 + 3600
        t2 = t1 + 3600
        entries = [
            HierarchyEntry("nz_emi", "OTA2201", "region", "Auckland", date(2020, 1, 1)),
            HierarchyEntry("nz_emi", "EMB0111", "region", "Auckland", date(2020, 1, 1), include_in_parent_rollup=False),
        ]
        spans = resolve_hierarchy_intervals(entries, tz="UTC", start_utc=t0, end_utc=t2, keys=("Auckland",))
        self.assertEqual(spans, (ResolvedHierarchySpan("OTA2201", "Auckland", t0, t2),))
        self.assertEqual(resolve_hierarchy_intervals(entries, tz="UTC", start_utc=t2, end_utc=t0), ())

        full_join, full_where, full_params = hier_join_clauses(spans, t0, t2, keyed=True)
        self.assertEqual(full_join, "JOIN _hier_map h ON o.entity_id = h.entity_id")
        self.assertEqual((full_where, full_params), ("AND o.entity_id IN (?) ", ["OTA2201"]))

        # Sub-window inside a wider span also qualifies for the simple equality join.
        sub_join, sub_where, sub_params = hier_join_clauses(spans, t0, t1, keyed=False)
        self.assertEqual((sub_join, sub_where, sub_params), ("JOIN _hier_map h ON o.entity_id = h.entity_id", "", []))

        # Split span requires range predicates on `_hier_map`.
        split = (
            ResolvedHierarchySpan("OTA2201", "Auckland", t0, t1),
            ResolvedHierarchySpan("OTA2201", "Metro", t1, t2),
        )
        range_join, _, _ = hier_join_clauses(split, t0, t2, keyed=False)
        self.assertIn("o.timestamp_utc >= h.eff_start_utc", range_join)

        with duckdb.connect(":memory:") as con:
            load_hier_map(con, split)
            rows = con.execute("SELECT entity_id, group_key, eff_start_utc, eff_end_utc FROM _hier_map ORDER BY eff_start_utc").fetchall()
            self.assertEqual(rows, [("OTA2201", "Auckland", t0, t1), ("OTA2201", "Metro", t1, t2)])
            load_hier_map(con, ())
            self.assertEqual(con.execute("SELECT COUNT(*) FROM _hier_map").fetchone(), (0,))


if __name__ == "__main__":
    unittest.main()
