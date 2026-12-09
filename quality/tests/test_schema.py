"""Boundary tests for `quality.schema` models, validation, and JSON codecs.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Verifies frozen dataclass validation, camelCase round-trips, derived
    properties, and line-independent `Violation.key` generation.
"""
from __future__ import annotations

import math
import unittest

from quality.schema import (
    DEFAULT_MAX_FUNCTION_SLOC,
    SCHEMA_VERSION,
    DagEdge,
    DagNode,
    DagReport,
    DocsReport,
    FunctionDepthReport,
    FunctionOffender,
    ModuleDepthMetric,
    PackageExportMetric,
    QualityReport,
    RatchetResult,
    TestHygieneReport,
    Violation,
    ViolationKind,
)


class CoreSchemaTest(unittest.TestCase):
    def test_violation_key_excludes_line_and_roundtrips(self) -> None:
        v1 = Violation(ViolationKind.DEEP_IMPORT, "a/b.py", "pkg.internal", 12, "deep")
        v2 = Violation(ViolationKind.DEEP_IMPORT, "a/b.py", "pkg.internal", 99, "deep")
        self.assertEqual(v1.key, "deep_import:a/b.py:pkg.internal")
        self.assertEqual(v1.key, v2.key)
        self.assertEqual(Violation.from_dict(v1.to_dict()), v1)

    def test_violation_rejects_invalid_fields(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 1)
        self.assertEqual(DEFAULT_MAX_FUNCTION_SLOC, 30)
        for bad_args in (
            (ViolationKind.IMPORT_CYCLE, "", "sym", 1, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", " ", 1, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", "sym", 0, "d"),
            (ViolationKind.IMPORT_CYCLE, "a.py", "sym", 1, ""),
        ):
            with self.assertRaises(ValueError):
                Violation(*bad_args)
        with self.assertRaises(ValueError):
            Violation.from_dict({"kind": "bogus", "path": "a.py", "symbol": "s", "line": 1, "detail": "d"})

    def test_dag_report_roundtrips_and_validates(self) -> None:
        dag = DagReport(
            5,
            4,
            (("a", "b"),),
            (PackageExportMetric("pkg", 3, True),),
            (
                Violation(ViolationKind.IMPORT_CYCLE, "a.py", "a -> b", 1, "cyc"),
                Violation(ViolationKind.LAYER_VIOLATION, "a.py", "b", 2, "layer"),
                Violation(ViolationKind.DEEP_IMPORT, "a.py", "b.c", 3, "deep"),
                Violation(ViolationKind.THIN_ENTRYPOINT, "cli.py", "x.y.z", 4, "thin"),
            ),
            nodes=(DagNode("pkg.a", "pkg/a.py", "pkg", 0, False, False),),
            edges=(DagEdge("pkg.a", "pkg.b", "pkg", "pkg", False, (ViolationKind.IMPORT_CYCLE,)),),
        )
        self.assertEqual((dag.cycle_count, dag.layer_violation_count, dag.deep_import_count, dag.thin_entrypoint_count), (1, 1, 1, 1))
        self.assertEqual(DagReport.from_dict(dag.to_dict()), dag)
        self.assertEqual(DagReport(1, 0, (), (), ()).nodes, ())
        with self.assertRaises(ValueError):
            DagReport(-1, 0, (), (), ())
        with self.assertRaises(ValueError):
            DagNode("pkg.a", "pkg/a.py", "pkg", -1, False, False)
        with self.assertRaises(ValueError):
            DagEdge("pkg.a", "pkg.b", "pkg", "pkg", False, ("bad",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PackageExportMetric("pkg", -1, False)

    def test_function_depth_report_roundtrips_and_validates(self) -> None:
        report = FunctionDepthReport(
            30,
            10,
            1,
            (FunctionOffender("m.py", "big", 10, 35),),
            2,
            4.5,
            (ModuleDepthMetric("m.py", 45, 3, 10, 4.5),),
            (Violation(ViolationKind.FUNCTION_TOO_LONG, "m.py", "big", 10, "35 > 30"),),
        )
        self.assertEqual(FunctionDepthReport.from_dict(report.to_dict()), report)
        for bad_ratio in (math.nan, math.inf, -0.1):
            with self.assertRaises(ValueError):
                ModuleDepthMetric("m.py", 10, 1, 2, bad_ratio)
        offenders = tuple(FunctionOffender("a.py", f"f{i}", i + 1, 35) for i in range(11))
        with self.assertRaises(ValueError):
            FunctionDepthReport(30, 20, 11, offenders, 0, 1.0, (), ())

    def test_top_level_quality_report_roundtrips_and_computes_summary(self) -> None:
        v_doc = Violation(ViolationKind.MISSING_DOC_SECTION, "a.py", "a", 1, "missing maintainer")
        tests = TestHygieneReport(2, 5, 0, 1, 0, 1, 2, ())
        docs = DocsReport(4, 3, 0, 1, (v_doc,))
        ratchet = RatchetResult((), (v_doc,), ())
        report = QualityReport(
            dag=DagReport(4, 2, (), (), ()),
            fn_depth=FunctionDepthReport(30, 8, 0, (), 1, 5.25, (), ()),
            tests=tests,
            docs=docs,
            ratchet=ratchet,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.all_violations, (v_doc,))
        self.assertEqual(report.summary_metrics()["allowlistedViolationCount"], 1)
        self.assertEqual(QualityReport.from_dict(report.to_dict()), report)
        self.assertFalse(RatchetResult((), (), ("stale:a.py:x",)).passed)
        with self.assertRaises(ValueError):
            DocsReport(2, 3, 0, 0, ())


if __name__ == "__main__":
    unittest.main()
