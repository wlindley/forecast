"""Boundary tests for `quality.analyzers.tests_hygiene` rules and pincers.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Tests mock-import/symbol/patch bans, stray fakes outside `fakes.py`,
    `boundaries/` inheritance inside `fakes.py` (direct & aliased), and the
    zero-assertion & `obj._private` Goodhart pincers.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quality.analyzers.tests_hygiene import analyze_test_hygiene
from quality.contract import LayerContract, PackageSpec
from quality.discovery import discover_repo
from quality.schema import ViolationKind


def _write(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestsHygieneAnalyzerTest(unittest.TestCase):
    def test_flags_mocks_stray_fakes_unbounded_fakes_and_counts_pincers(self) -> None:
        contract = LayerContract((PackageSpec("pkg", "pkg", ("pkg",), (), ("pkg",)),))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pkg" / "__init__.py", "")
            _write(
                root / "pkg" / "tests" / "fakes.py",
                "from dataclasses import dataclass\n"
                "from pkg.boundaries.clock import Clock\n"
                "import pkg.boundaries.http as http_b\n"
                "@dataclass(frozen=True)\n"
                "class Record:\n"
                "    x: int\n"
                "class GoodClock(Clock):\n"
                "    pass\n"
                "class GoodHttp(http_b.HttpClient):\n"
                "    pass\n"
                "class BadFake:\n"
                "    pass\n",
            )
            _write(
                root / "pkg" / "tests" / "test_mod.py",
                "import unittest\n"
                "from unittest.mock import MagicMock, patch\n"
                "class StrayFake:\n"
                "    pass\n"
                "class MyTest(unittest.TestCase):\n"
                "    @patch('os.getcwd')\n"
                "    def test_zero_assert(self, m):\n"
                "        x = MagicMock()\n"
                "        _ = x._secret\n"
                "        _ = self._ok_self\n"
                "        _ = x.__class__\n"
                "    def test_with_assert(self):\n"
                "        self.assertTrue(True)\n",
            )
            report = analyze_test_hygiene(discover_repo(root, contract))

        self.assertEqual(report.test_file_count, 2)
        self.assertEqual(report.test_method_count, 2)
        self.assertEqual(report.zero_assertion_test_count, 1)
        self.assertEqual(report.private_attr_access_count, 1)
        self.assertGreaterEqual(report.mock_usage_count, 3)
        self.assertEqual(report.stray_fake_count, 1)
        self.assertEqual(report.fake_missing_boundary_count, 1)
        triples = {(v.kind, v.path, v.symbol) for v in report.violations}
        self.assertIn((ViolationKind.STRAY_FAKE, "pkg/tests/test_mod.py", "StrayFake"), triples)
        self.assertIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "BadFake"), triples)
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "GoodClock"), triples)
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "GoodHttp"), triples)
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "Record"), triples)

    def test_allows_imported_production_abcs_in_fakes_while_rejecting_non_abcs(self) -> None:
        contract = LayerContract((PackageSpec("pkg", "pkg", ("pkg",), (), ("pkg",)),))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "pkg" / "__init__.py", "from pkg.domain import DomainAbc\n")
            _write(
                root / "pkg" / "domain.py",
                "from abc import ABC, abstractmethod\n"
                "from typing import Protocol\n"
                "class DomainAbc(ABC):\n"
                "    @abstractmethod\n"
                "    def run(self) -> int: ...\n"
                "class SubDomainAbc(DomainAbc):\n"
                "    pass\n"
                "class NonBoundaryProto(Protocol):\n"
                "    def ping(self) -> None: ...\n"
                "class ConcreteHelper:\n"
                "    pass\n",
            )
            _write(
                root / "pkg" / "tests" / "fakes.py",
                "from pkg import DomainAbc\n"
                "import pkg.domain as dom\n"
                "from pkg.domain import ConcreteHelper, NonBoundaryProto\n"
                "class FakeDirect(DomainAbc):\n"
                "    def run(self) -> int: return 1\n"
                "class FakeAliased(dom.SubDomainAbc):\n"
                "    def run(self) -> int: return 2\n"
                "class FakeSub(FakeDirect):\n"
                "    pass\n"
                "class BadProtoFake(NonBoundaryProto):\n"
                "    def ping(self) -> None: pass\n"
                "class BadConcreteFake(ConcreteHelper):\n"
                "    pass\n",
            )
            report = analyze_test_hygiene(discover_repo(root, contract))

        triples = {(v.kind, v.path, v.symbol) for v in report.violations}
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "FakeDirect"), triples)
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "FakeAliased"), triples)
        self.assertNotIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "FakeSub"), triples)
        self.assertIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "BadProtoFake"), triples)
        self.assertIn((ViolationKind.FAKE_MISSING_BOUNDARY, "pkg/tests/fakes.py", "BadConcreteFake"), triples)
        self.assertEqual(report.fake_missing_boundary_count, 2)


if __name__ == "__main__":
    unittest.main()
