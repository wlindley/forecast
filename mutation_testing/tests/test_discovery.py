"""Boundary tests for `mutation_testing.discovery`."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from quality import load_layer_contract

from mutation_testing.discovery import discover_mutation_targets, hash_test_suite_sha256


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DiscoveryTest(unittest.TestCase):
    def test_discovers_modules_maps_longest_prefix_suites_and_hashes_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layers = {
                "schemaVersion": 1,
                "packages": [
                    {"name": "forecast_common", "root": "forecast_common", "importRoots": ["forecast_common"], "allowedDependencies": [], "publicEntrypoints": ["forecast_common"], "entrypoints": []},
                    {"name": "tools", "root": "tools", "importRoots": ["tools", "issue_agent"], "allowedDependencies": ["forecast_common"], "publicEntrypoints": ["issue_agent"], "entrypoints": []},
                    {"name": "infra", "root": "infra", "importRoots": ["infra"], "allowedDependencies": [], "publicEntrypoints": ["infra"], "entrypoints": []},
                ],
            }
            layers_path = root / "quality/contract/layers.json"
            _write(layers_path, json.dumps(layers))
            _write(root / "forecast_common/__init__.py", "from .clock import now\n")
            _write(root / "forecast_common/__main__.py", "print('hi')\n")
            _write(root / "forecast_common/empty.py", '"""Only docstring."""\n# comment\n')
            _write(root / "forecast_common/clock.py", "def now() -> int:\n    return 1\n")
            _write(root / "forecast_common/tests/__init__.py", "")
            _write(root / "forecast_common/tests/test_clock.py", "def test_ok(): pass\n")
            _write(root / "tools/run_tests.py", "def run() -> int:\n    return 0\n")
            _write(root / "tools/tests/test_run.py", "def test_run(): pass\n")
            _write(root / "tools/issue_agent/__init__.py", "")
            _write(root / "tools/issue_agent/worker.py", "def work(x: int) -> int:\n    return x + 1\n")
            _write(root / "tools/issue_agent/tests/__init__.py", "")
            _write(root / "tools/issue_agent/tests/test_worker.py", "def test_w(): pass\n")
            _write(root / "infra/script.py", "x = 1\n")
            _write(root / "infra/tests/test_script.py", "def test_i(): pass\n")

            contract = load_layer_contract(layers_path)
            targets = discover_mutation_targets(root, contract)
            by_path = {t.path: t for t in targets}
            self.assertEqual(sorted(by_path), ["forecast_common/clock.py", "tools/issue_agent/worker.py", "tools/run_tests.py"])
            self.assertEqual(by_path["forecast_common/clock.py"].test_suite_dir, "forecast_common/tests")
            self.assertEqual(by_path["forecast_common/clock.py"].pythonpath_entries, (".",))
            self.assertEqual(by_path["tools/run_tests.py"].test_suite_dir, "tools/tests")
            self.assertEqual(by_path["tools/issue_agent/worker.py"].test_suite_dir, "tools/issue_agent/tests")
            self.assertEqual(by_path["tools/issue_agent/worker.py"].pythonpath_entries, (".", "tools"))
            h1 = hash_test_suite_sha256(root / "forecast_common/tests")
            _write(root / "forecast_common/tests/test_clock.py", "def test_ok(): assert True\n")
            self.assertNotEqual(h1, hash_test_suite_sha256(root / "forecast_common/tests"))

    def test_excludes_modules_without_matching_test_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layers = {"schemaVersion": 1, "packages": [{"name": "quality", "root": "quality", "importRoots": ["quality"], "allowedDependencies": [], "publicEntrypoints": ["quality"], "entrypoints": []}]}
            _write(root / "quality/contract/layers.json", json.dumps(layers))
            _write(root / "quality/__init__.py", "")
            _write(root / "quality/core.py", "def f(x: int) -> int:\n    return x\n")
            self.assertEqual(discover_mutation_targets(root, load_layer_contract(root / "quality/contract/layers.json")), ())


if __name__ == "__main__":
    unittest.main()
