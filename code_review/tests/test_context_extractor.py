"""Unit tests for AST context extraction, test matching, public API surface, and proxies."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from code_review.context_extractor import discover_review_units, extract_public_api_surface
from code_review.proxy_builder import build_module_proxies
from quality import discover_repo, load_layer_contract, run_quality_analysis
from status_page import HotspotEntry


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_sample_repo(root: Path) -> None:
    layers = {
        "schemaVersion": 1,
        "packages": [
            {"name": "demo", "root": "demo", "importRoots": ["demo"], "allowedDependencies": [], "publicEntrypoints": ["demo"], "entrypoints": []},
        ],
    }
    _write(root / "quality/contract/layers.json", json.dumps(layers))
    _write(root / "quality/contract/allowlist.json", json.dumps({"schemaVersion": 1, "entries": []}))
    _write(root / "demo/__init__.py", '"""Demo.\n\nUser docs:\n    Demo.\n\nMaintainer docs:\n    Demo.\n"""\nfrom demo.core import Widget, compute\n__all__ = ["Widget", "compute"]\n')
    big_body = "\n".join(f"    total += {i}" for i in range(1, 55))
    core_src = (
        '"""Core.\n\nUser docs:\n    Core.\n\nMaintainer docs:\n    Core.\n"""\n'
        "from dataclasses import dataclass\nfrom enum import StrEnum\n\n"
        '__all__ = ["Kind", "Widget", "compute"]\n\n'
        "class Kind(StrEnum):\n    FAST = 'fast'\n\n"
        "@dataclass(frozen=True)\nclass Widget:\n    name: str\n    def describe(self) -> str:\n        '''Return label.'''\n        return self.name\n    def _secret(self) -> int:\n        return 99\n\n"
        f"def compute(x: int) -> int:\n    '''Compute sum.'''\n    total = x\n{big_body}\n    return total\n"
    )
    _write(root / "demo/core.py", core_src)
    _write(root / "demo/small.py", '"""Small.\n\nUser docs:\n    Small.\n\nMaintainer docs:\n    Small.\n"""\ndef tiny() -> int:\n    return 1\n')
    _write(root / "demo/caller.py", '"""Caller.\n\nUser docs:\n    Caller.\n\nMaintainer docs:\n    Caller.\n"""\nfrom demo import Widget, compute\ndef run() -> str:\n    w = Widget("a")\n    return f"{w.describe()}:{compute(1)}"\n')
    _write(root / "demo/tests/__init__.py", "")
    _write(root / "demo/tests/test_core.py", "import unittest\nfrom demo.core import compute\nclass T(unittest.TestCase):\n    def test_compute(self) -> None:\n        self.assertGreater(compute(1), 10)\n")


class ContextExtractorAndProxiesTest(unittest.TestCase):
    def test_discovers_over_50_sloc_with_callers_tests_and_proxies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_sample_repo(root)
            contract = load_layer_contract(root / "quality/contract/layers.json")
            repo = discover_repo(root, contract)
            report = run_quality_analysis(root, layers_path=root / "quality/contract/layers.json", allowlist_path=root / "quality/contract/allowlist.json")

            units = discover_review_units(repo, report, min_sloc=50)
            self.assertEqual([u.file.rel_path for u in units], ["demo/core.py"])
            unit = units[0]
            self.assertGreater(unit.sloc, 50)
            self.assertEqual(len(unit.caller_excerpts), 1)
            self.assertEqual(unit.caller_excerpts[0].path, "demo/caller.py")
            self.assertIn("compute(1)", unit.caller_excerpts[0].text)
            self.assertEqual([t.rel_path for t in unit.test_files], ["demo/tests/test_core.py"])
            self.assertIn("class Widget:", unit.public_api_surface)
            self.assertNotIn("_secret", unit.public_api_surface)
            self.assertNotIn("total += 10", unit.public_api_surface)
            self.assertEqual(len(unit.unit_hash), 16)
            self.assertEqual(len(unit.callers_hash), 16)

            hs = HotspotEntry("demo/core.py", "demo", unit.sloc, 3, 2.5, 40, 10, 0.7, 0.88, 91.2, False)
            proxies = build_module_proxies(unit, report, hs, 91.2)
            self.assertEqual(proxies.d2.hotspot_rank, 0.88)
            self.assertEqual(proxies.d3.test_path, "demo/tests/test_core.py")
            self.assertEqual(proxies.d3.test_method_count, 1)
            self.assertEqual(proxies.d3.branch_coverage_pct, 91.2)
            self.assertEqual(proxies.d4.frozen_dataclass_count, 1)
            self.assertEqual(proxies.d4.enum_count, 1)
            self.assertEqual(proxies.d4.typed_public_ratio, 1.0)
            self.assertTrue(proxies.d4.has_explicit_all)

    def test_public_api_surface_handles_syntax_error_gracefully(self) -> None:
        self.assertEqual(extract_public_api_surface("def broken(:\n"), "")


if __name__ == "__main__":
    unittest.main()
