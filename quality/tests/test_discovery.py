"""Boundary tests for `quality.discovery` file walking and module resolution.

User docs:
    Run with `python3 -m unittest discover -v -s quality/tests -t .`.

Maintainer docs:
    Uses temporary synthetic repository trees to verify package chains, nested
    subpackages (`issue_agent`, `forecast_deploy`), flat scripts, test
    partitioning, and ignored directories.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from quality.contract import LayerContract, PackageSpec
from quality.discovery import discover_repo


def _write(path: Path, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class DiscoveryTest(unittest.TestCase):
    def test_discovers_packages_nested_packages_flat_scripts_and_tests(self) -> None:
        contract = LayerContract((
            PackageSpec("core", "core", ("core",), (), ("core",)),
            PackageSpec("tools", "tools", ("tools", "issue_agent"), (), ("issue_agent",)),
            PackageSpec("infra", "infra", ("infra", "forecast_deploy"), (), ("forecast_deploy",)),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "core" / "__init__.py")
            _write(root / "core" / "mod.py")
            _write(root / "core" / "tests" / "__init__.py")
            _write(root / "core" / "tests" / "test_mod.py")
            _write(root / "tools" / "run_tests.py")
            _write(root / "tools" / "issue_agent" / "__init__.py")
            _write(root / "tools" / "issue_agent" / "dispatch.py")
            _write(root / "infra" / "svc-a" / "handler.py")
            _write(root / "infra" / "svc-b" / "handler.py")
            _write(root / "core" / "node_modules" / "ignored.py")
            _write(root / "core" / ".hidden" / "ignored.py")
            repo = discover_repo(root, contract)

        prod_map = {f.rel_path: (f.module_name, f.is_package, f.package) for f in repo.production_files}
        self.assertEqual(prod_map["core/__init__.py"], ("core", True, "core"))
        self.assertEqual(prod_map["core/mod.py"], ("core.mod", False, "core"))
        self.assertEqual(prod_map["tools/run_tests.py"], ("tools.run_tests", False, "tools"))
        self.assertEqual(prod_map["tools/issue_agent/dispatch.py"], ("issue_agent.dispatch", False, "tools"))
        self.assertNotEqual(prod_map["infra/svc-a/handler.py"][0], prod_map["infra/svc-b/handler.py"][0])
        self.assertEqual([f.rel_path for f in repo.test_files], ["core/tests/__init__.py", "core/tests/test_mod.py"])

    def test_missing_package_directory_is_safely_skipped(self) -> None:
        contract = LayerContract((PackageSpec("missing", "does_not_exist", ("missing",), (), ()),))
        with tempfile.TemporaryDirectory() as tmp:
            repo = discover_repo(Path(tmp), contract)
        self.assertEqual(repo.production_files, ())
        self.assertEqual(repo.test_files, ())


if __name__ == "__main__":
    unittest.main()
