"""Boundary tests for `quality.analyzers.dag` graph and boundary rules.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Constructs synthetic multi-package repos in temp directories to verify
    Tarjan SCC cycles, layer violations, deep imports, relative imports,
    thin-entrypoint rules, and `__all__` export counts.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quality.analyzers.dag import analyze_dag
from quality.contract import LayerContract, PackageSpec
from quality.discovery import discover_repo
from quality.schema import ViolationKind


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DagAnalyzerTest(unittest.TestCase):
    def test_detects_cycles_self_loops_and_flat_script_cycles(self) -> None:
        contract = LayerContract((
            PackageSpec("core", "core", ("core",), (), ("core",)),
            PackageSpec("svc", "svc", ("svc",), (), ()),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "core" / "__init__.py", "__all__ = ['a', 'b']\n")
            _write(root / "core" / "a.py", "from . import b\n")
            _write(root / "core" / "b.py", "from core.c import x\n")
            _write(root / "core" / "c.py", "from .a import y\n")
            _write(root / "core" / "selfloop.py", "import core.selfloop\n")
            _write(root / "svc" / "one.py", "import two\n")
            _write(root / "svc" / "two.py", "import one\n")
            report = analyze_dag(discover_repo(root, contract), contract)

        self.assertEqual(report.cycle_count, 3)
        self.assertIn(("core.a", "core.b", "core.c"), report.cycles)
        self.assertIn(("core.selfloop",), report.cycles)
        self.assertIn(("svc.one", "svc.two"), report.cycles)
        exports = {e.package: (e.public_export_count, e.has_explicit_all) for e in report.package_exports}
        self.assertEqual(exports["core"], (2, True))
        self.assertEqual(exports["svc"], (0, False))

    def test_detects_layer_deep_import_and_thin_entrypoint_violations(self) -> None:
        contract = LayerContract((
            PackageSpec("core", "core", ("core",), (), ("core",)),
            PackageSpec("app", "app", ("app",), ("core",), ("app",), ("app/cli.py",)),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "core" / "__init__.py", "from core.internal import API\n_priv = 1\n")
            _write(root / "core" / "internal.py", "import app\nAPI = 1\n")
            _write(root / "app" / "__init__.py", "__all__ = ['run']\n")
            _write(root / "app" / "sub" / "__init__.py", "")
            _write(root / "app" / "sub" / "impl.py", "X = 1\n")
            _write(root / "app" / "worker.py", "from core import API\nfrom core.internal import API as A2\n")
            _write(root / "app" / "cli.py", "from app import worker\nfrom app.sub.impl import X\nfrom core.internal import API\n")
            report = analyze_dag(discover_repo(root, contract), contract)

        by_kind = {(v.kind, v.path, v.symbol) for v in report.violations}
        self.assertIn((ViolationKind.LAYER_VIOLATION, "core/internal.py", "app"), by_kind)
        self.assertIn((ViolationKind.DEEP_IMPORT, "app/worker.py", "core.internal"), by_kind)
        self.assertIn((ViolationKind.THIN_ENTRYPOINT, "app/cli.py", "app.sub.impl"), by_kind)
        self.assertIn((ViolationKind.THIN_ENTRYPOINT, "app/cli.py", "core.internal"), by_kind)
        self.assertNotIn((ViolationKind.THIN_ENTRYPOINT, "app/cli.py", "app.worker"), by_kind)
        self.assertNotIn((ViolationKind.DEEP_IMPORT, "app/worker.py", "core"), by_kind)
        exports = {e.package: (e.public_export_count, e.has_explicit_all) for e in report.package_exports}
        self.assertEqual(exports["core"], (1, False))
        self.assertEqual(exports["app"], (1, True))

    def test_emits_layer_bands_nodes_and_tagged_edges(self) -> None:
        contract = LayerContract((
            PackageSpec("base", "base", ("base",), (), ("base",)),
            PackageSpec("mid", "mid", ("mid",), ("base",), ("mid",)),
            PackageSpec("top", "top", ("top",), ("mid",), ("top",), ("top/cli.py",)),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "base" / "__init__.py", "from base.impl import X\n")
            _write(root / "base" / "impl.py", "import mid\nX = 1\n")
            _write(root / "mid" / "__init__.py", "from base import X\n")
            _write(root / "top" / "__init__.py", "")
            _write(root / "top" / "cli.py", "from mid import X\nfrom base.impl import X as Y\n")
            report = analyze_dag(discover_repo(root, contract), contract)

        nodes = {n.module: n for n in report.nodes}
        self.assertEqual(nodes["base"].layer_band, 0)
        self.assertEqual(nodes["mid"].layer_band, 1)
        self.assertEqual(nodes["top.cli"].layer_band, 2)
        self.assertTrue(nodes["top.cli"].is_entrypoint)
        edges = {(e.source, e.target): e for e in report.edges}
        self.assertEqual(edges[("top.cli", "mid")].violation_kinds, ())
        self.assertTrue(edges[("top.cli", "mid")].cross_package)
        self.assertIn(ViolationKind.IMPORT_CYCLE, edges[("mid", "base")].violation_kinds)
        self.assertIn(ViolationKind.LAYER_VIOLATION, edges[("base.impl", "mid")].violation_kinds)
        self.assertIn(ViolationKind.IMPORT_CYCLE, edges[("base.impl", "mid")].violation_kinds)
        self.assertIn(ViolationKind.DEEP_IMPORT, edges[("top.cli", "base.impl")].violation_kinds)
        self.assertIn(ViolationKind.THIN_ENTRYPOINT, edges[("top.cli", "base.impl")].violation_kinds)

    def test_handles_shared_leaf_package_with_submodule_entrypoints_across_three_bands(self) -> None:
        contract = LayerContract((
            PackageSpec(
                "forecast_common", "forecast_common", ("forecast_common",), (),
                ("forecast_common", "forecast_common.clock", "forecast_common.validation"),
            ),
            PackageSpec("forecast_data", "forecast_data", ("forecast_data",), ("forecast_common",), ("forecast_data",)),
            PackageSpec(
                "forecasting", "forecasting", ("forecasting",),
                ("forecast_common", "forecast_data"), ("forecasting",),
            ),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "forecast_common" / "__init__.py", '"""Leaf."""\n')
            _write(root / "forecast_common" / "clock.py", "def now(): return 1\n")
            _write(root / "forecast_common" / "validation.py", "def ok(x): return x\n")
            _write(root / "forecast_data" / "__init__.py", "from forecast_common.clock import now\n")
            _write(root / "forecasting" / "__init__.py", "from forecast_common.validation import ok\nimport forecast_data\n")
            report = analyze_dag(discover_repo(root, contract), contract)

        self.assertEqual(report.violations, ())
        self.assertEqual(contract.layer_bands(), {"forecast_common": 0, "forecast_data": 1, "forecasting": 2})
        nodes = {n.module: n for n in report.nodes}
        self.assertEqual(nodes["forecast_common.clock"].layer_band, 0)
        self.assertEqual(nodes["forecast_data"].layer_band, 1)
        self.assertEqual(nodes["forecasting"].layer_band, 2)
        edges = {(e.source, e.target): e for e in report.edges}
        self.assertEqual(edges[("forecast_data", "forecast_common.clock")].violation_kinds, ())
        self.assertEqual(edges[("forecasting", "forecast_common.validation")].violation_kinds, ())


if __name__ == "__main__":
    unittest.main()
