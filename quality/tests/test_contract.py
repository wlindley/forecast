"""Boundary tests for `quality.contract` layer and allowlist loaders.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Exercises valid loads plus fast-fail rejection of dependency cycles,
    unknown packages, duplicate import roots, malformed keys, and empty reasons.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from quality.contract import AllowlistContract, AllowlistEntry, LayerContract, PackageSpec, load_allowlist, load_layer_contract


class ContractTest(unittest.TestCase):
    def test_load_layer_contract_resolves_packages_and_entrypoints(self) -> None:
        payload = {
            "schemaVersion": 1,
            "packages": [
                {"name": "core", "root": "core", "importRoots": ["core"], "allowedDependencies": [], "publicEntrypoints": ["core"]},
                {"name": "app", "root": "app", "importRoots": ["app"], "allowedDependencies": ["core"], "publicEntrypoints": ["app"], "entrypoints": ["app/cli.py"]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layers.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            contract = load_layer_contract(path)
        self.assertEqual(contract.package_by_name("app").allowed_dependencies, ("core",))
        self.assertEqual(contract.package_for_import_root("core"), contract.package_by_name("core"))
        self.assertIsNone(contract.package_for_import_root("unknown"))
        self.assertEqual(contract.package_for_path("app/cli.py"), contract.package_by_name("app"))
        self.assertTrue(contract.is_entrypoint("app/cli.py"))
        self.assertFalse(contract.is_entrypoint("app/other.py"))

    def test_layer_contract_rejects_cycles_unknown_deps_and_duplicates(self) -> None:
        a = PackageSpec("a", "a", ("a",), ("b",), ("a",))
        b = PackageSpec("b", "b", ("b",), ("a",), ("b",))
        with self.assertRaises(ValueError):
            LayerContract((a, b))
        with self.assertRaises(ValueError):
            LayerContract((PackageSpec("a", "a", ("a",), ("missing",), ("a",)),))
        with self.assertRaises(ValueError):
            LayerContract((PackageSpec("a", "a", ("dup",), (), ()), PackageSpec("b", "b", ("dup",), (), ())))
        with self.assertRaises(ValueError):
            LayerContract((PackageSpec("a", "a", ("a",), (), ()), PackageSpec("a", "a2", ("a2",), (), ())))

    def test_allowlist_validates_keys_duplicates_and_reasons(self) -> None:
        payload = {"schemaVersion": 1, "entries": [{"key": "deep_import:a/b.py:c.d", "reason": "legacy"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "allowlist.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            allowlist = load_allowlist(path)
        self.assertEqual(allowlist.keys, frozenset({"deep_import:a/b.py:c.d"}))
        with self.assertRaises(ValueError):
            AllowlistEntry("bad_kind:a.py:x", "reason")
        with self.assertRaises(ValueError):
            AllowlistEntry("deep_import:a.py:x", "  ")
        with self.assertRaises(ValueError):
            AllowlistContract((AllowlistEntry("deep_import:a.py:x", "r1"), AllowlistEntry("deep_import:a.py:x", "r2")))


if __name__ == "__main__":
    unittest.main()
