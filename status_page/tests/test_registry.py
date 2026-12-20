from __future__ import annotations

import unittest

from status_page.collectors.external import ExternalSnapshotCollector
from status_page.collectors.overview import OverviewCollector
from status_page.models import SectionCategory
from status_page.registry import (
    CollectorRegistry,
    DuplicateCollectorError,
    create_default_registry,
)


class CollectorRegistryTest(unittest.TestCase):
    def test_register_lookup_order_and_duplicate_rejection(self) -> None:
        overview = OverviewCollector()
        models = ExternalSnapshotCollector(
            "models", SectionCategory.FORECASTING, "Models", "Top-N models."
        )
        reg = CollectorRegistry([overview])
        reg.register(models)

        self.assertEqual(len(reg), 2)
        self.assertIn("overview", reg)
        self.assertNotIn("unknown", reg)
        self.assertIs(reg.get("overview"), overview)
        self.assertEqual(reg.section_ids(), ("overview", "models"))
        self.assertEqual(reg.collectors(), (overview, models))
        self.assertEqual(
            [d.section_id for d in reg.descriptors()],
            ["overview", "models"],
        )

        with self.assertRaises(DuplicateCollectorError):
            reg.register(OverviewCollector())
        with self.assertRaises(KeyError):
            reg.get("missing")
        with self.assertRaises(TypeError):
            reg.register("not-a-collector")  # type: ignore[arg-type]

    def test_default_registry_wires_overview_and_planned_roadmap_sections(self) -> None:
        reg = create_default_registry()
        expected_ids = (
            "overview",
            "active_model",
            "models",
            "data_granularity",
            "pipeline_health",
            "code_quality",
            "code_review",
            "ops_harness",
        )
        section_ids = reg.section_ids()
        self.assertEqual(section_ids[0], "overview")
        self.assertTrue(set(expected_ids).issubset(section_ids))
        self.assertEqual(len(section_ids), len(set(section_ids)))
        categories = {desc.category for desc in reg.descriptors()}
        self.assertEqual(categories, set(SectionCategory))
        self.assertEqual(reg.get("overview").descriptor.mode, "in_ci")
        self.assertEqual(reg.get("code_quality").descriptor.mode, "in_ci")
        for external_id in ("active_model", "models", "data_granularity", "pipeline_health", "code_review", "ops_harness"):
            self.assertEqual(reg.get(external_id).descriptor.mode, "external")
        self.assertEqual(reg.get("code_review").descriptor.freshness_max_age_seconds, 48 * 3600)


if __name__ == "__main__":
    unittest.main()
