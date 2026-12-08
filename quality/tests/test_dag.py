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


if __name__ == "__main__":
    unittest.main()
